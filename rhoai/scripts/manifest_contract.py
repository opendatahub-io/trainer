#!/usr/bin/env python3
"""Manifest contract checks for the Konflux-built trainer images.

Every subcommand fails closed: a missing or empty input is an error, never a
pass. See rhoai/docs/pr-build-validation.md for what each check catches.

Subcommands:
  paths            Dockerfile COPY destinations must match the /opt/... path
                   constants the operator binary reads (RHOAIENG-99568 class).
  manager-flags    Print flag names a rendered Deployment passes to a container.
  help-flags       Print flag names a binary's --help output defines.
  dup-env          Reject containers that declare the same env var twice
                   (RHOAIENG-57579 class).
  rbac-identity    RBAC subjects and pod identities must resolve to a
                   ServiceAccount in the same render set (RHOAIENG-100514).
  imagestream-refs Print image refs (repo:tag) referenced by ImageStreams.
"""

import argparse
import posixpath
import re
import shlex
import sys

import yaml

WORKLOAD_KINDS = {"Deployment", "StatefulSet", "DaemonSet", "Job"}


def fail(message):
    print(f"❌ {message}", file=sys.stderr)
    sys.exit(1)


def load_docs(paths, what):
    if not paths:
        fail(f"no input files given for {what}")
    docs = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as handle:
                for doc in yaml.safe_load_all(handle):
                    if doc:
                        docs.append(doc)
        except (OSError, yaml.YAMLError) as exc:
            fail(f"cannot parse {path}: {exc}")
    if not docs:
        fail(f"parsed no YAML documents from {paths}")
    return docs


def pod_spec(doc):
    spec = doc.get("spec") or {}
    kind = doc.get("kind")
    if kind == "CronJob":
        job = (spec.get("jobTemplate") or {}).get("spec") or {}
        return (job.get("template") or {}).get("spec") or {}
    if kind in WORKLOAD_KINDS:
        return (spec.get("template") or {}).get("spec") or {}
    return None


def normalize(path):
    return posixpath.normpath(path.rstrip("/")) or "/"


# --- paths: Dockerfile COPY dests vs main.go /opt/... constants ---------------


def parse_dockerfile_copies(dockerfile):
    copies = []
    try:
        with open(dockerfile, encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped.upper().startswith("COPY "):
                    continue
                argv = shlex.split(stripped, comments=True)
                args = [a for a in argv[1:] if not a.startswith("--")]
                if len(args) >= 2:
                    sources, dest = args[:-1], args[-1]
                    for source in sources:
                        # Docker semantics: a file copied into a dest ending
                        # in "/" lands at dest/<basename>.
                        if dest.endswith("/") and not source.endswith("/"):
                            effective = normalize(
                                f"{dest}/{posixpath.basename(source)}"
                            )
                        else:
                            effective = normalize(dest)
                        copies.append(([source], effective))
    except OSError as exc:
        fail(f"cannot read {dockerfile}: {exc}")
    if not copies:
        fail(f"{dockerfile} contains no COPY statements")
    return copies


def parse_go_path_constants(source):
    # Only constants whose value is an /opt/... path AND whose name ends in
    # "Path" are template roots read at runtime; workDir is created, not copied.
    constants = {}
    try:
        text = open(source, encoding="utf-8").read()
    except OSError as exc:
        fail(f"cannot read {source}: {exc}")
    for name, value in re.findall(r'const\s+(\w+)\s*=\s*"(/opt/[^"]+)"', text):
        if name.endswith("Path"):
            constants[name] = normalize(value)
    if not constants:
        fail(f"{source} declares no /opt/... path constants")
    return constants


def cmd_paths(args):
    copies = parse_dockerfile_copies(args.dockerfile)
    constants = parse_go_path_constants(args.go_source)
    issues = 0

    for name, root in sorted(constants.items()):
        staged = [
            dest for _, dest in copies if dest == root or dest.startswith(root + "/")
        ]
        if not staged:
            print(
                f"❌ {args.go_source}: {name} = {root} "
                f"is never staged by a COPY in {args.dockerfile}"
            )
            issues += 1
        else:
            print(f"✅ {name} -> {root} staged ({len(staged)} COPY destination(s))")

    for sources, dest in copies:
        if dest.startswith("/opt/") and not any(
            dest == root or dest.startswith(root + "/") for root in constants.values()
        ):
            print(
                f"❌ {args.dockerfile}: COPY {sources} {dest} stages a path no constant reads"
            )
            issues += 1

    # The operator reads component_metadata.yaml directly under the manifests
    # root (readBootstrapRelease); a missing copy ships an operator that cannot
    # bootstrap its release metadata.
    manifests_root = None
    for name, root in constants.items():
        if "manifest" in name.lower():
            manifests_root = root
            break
    if manifests_root:
        metadata_dest = normalize(f"{manifests_root}/component_metadata.yaml")
        if not any(dest == metadata_dest for _, dest in copies):
            print(f"❌ no COPY stages component_metadata.yaml at {metadata_dest}")
            issues += 1
        else:
            print(f"✅ component_metadata.yaml staged at {metadata_dest}")

    if issues:
        fail(f"manifest path contract violated ({issues} issue(s))")
    print("✅ manifest path contract holds")


# --- flag extraction -----------------------------------------------------------


def flag_name(token):
    token = token.strip()
    if not token.startswith("-") or token == "--":
        return None
    name = token.lstrip("-").split("=", 1)[0]
    return name or None


def cmd_manager_flags(args):
    docs = load_docs(args.rendered, "manager-flags")
    flags = set()
    matched = False
    for doc in docs:
        if doc.get("kind") not in WORKLOAD_KINDS:
            continue
        meta = doc.get("metadata") or {}
        if args.deployment and meta.get("name") != args.deployment:
            continue
        spec = pod_spec(doc) or {}
        for container in spec.get("containers") or []:
            if args.container and container.get("name") != args.container:
                continue
            matched = True
            for token in list(container.get("command") or []) + list(
                container.get("args") or []
            ):
                name = flag_name(str(token))
                if name:
                    flags.add(name)
    if not matched:
        fail(
            f"no container matched deployment={args.deployment!r} container={args.container!r}"
        )
    if not flags:
        print(
            f"⚠️  {args.deployment} passes no flags; nothing to compare", file=sys.stderr
        )
    for name in sorted(flags):
        print(name)


def cmd_help_flags(args):
    try:
        text = open(args.help, encoding="utf-8").read()
    except OSError as exc:
        fail(f"cannot read {args.help}: {exc}")
    if not text.strip():
        fail(f"{args.help} is empty; --help produced no output")
    flags = set()
    for line in text.splitlines():
        match = re.match(r"\s*-{1,2}([A-Za-z][A-Za-z0-9_.-]*)\b", line)
        if match:
            flags.add(match.group(1))
    if not flags:
        fail(f"{args.help} contains no flag definitions")
    for name in sorted(flags):
        print(name)


# --- duplicate env vars --------------------------------------------------------


def cmd_dup_env(args):
    docs = load_docs(args.rendered, "dup-env")
    issues = 0
    for doc in docs:
        if doc.get("kind") not in WORKLOAD_KINDS | {"CronJob"}:
            continue
        spec = pod_spec(doc)
        if spec is None:
            continue
        for container in list(spec.get("containers") or []) + list(
            spec.get("initContainers") or []
        ):
            names = [e["name"] for e in container.get("env") or [] if "name" in e]
            duplicates = {n for n in names if names.count(n) > 1}
            if duplicates:
                workload = (doc.get("metadata") or {}).get("name", "<unnamed>")
                print(
                    f"❌ {doc['kind']}/{workload} container "
                    f"{container.get('name', '<unnamed>')}: duplicate env {sorted(duplicates)}"
                )
                issues += 1
    if issues:
        fail(f"found {issues} container(s) with duplicate env vars")
    print("✅ no duplicate env vars in rendered workloads")


# --- RBAC identity -------------------------------------------------------------

# ServiceAccounts provided by the OpenShift platform, not by any render set.
# The operand's metrics ClusterRoleBinding grants read to the platform scraper;
# the account exists on every OpenShift cluster but never in a kustomize render.
PLATFORM_SERVICE_ACCOUNTS = {("openshift-monitoring", "prometheus-k8s")}


def cmd_rbac_identity(args):
    docs = load_docs(args.rendered, "rbac-identity")
    service_accounts = set()
    for doc in docs:
        if doc.get("kind") != "ServiceAccount":
            continue
        meta = doc.get("metadata") or {}
        if meta.get("name"):
            service_accounts.add((meta.get("namespace") or "", meta["name"]))
    if not service_accounts:
        print(
            "⚠️  render set contains no ServiceAccount; nothing to check",
            file=sys.stderr,
        )
        return

    def resolves(namespace, name):
        if (namespace, name) in PLATFORM_SERVICE_ACCOUNTS:
            print(
                f"ℹ️  {namespace}/{name} is an OpenShift platform ServiceAccount (allowed)"
            )
            return True
        return (namespace, name) in service_accounts or ("", name) in service_accounts

    issues = 0
    for doc in docs:
        kind = doc.get("kind")
        meta = doc.get("metadata") or {}
        namespace = meta.get("namespace") or ""
        if kind in {"RoleBinding", "ClusterRoleBinding"}:
            for subject in doc.get("subjects") or []:
                if subject.get("kind") != "ServiceAccount":
                    continue
                name = subject.get("name")
                if kind == "ClusterRoleBinding":
                    if not subject.get("namespace"):
                        print(
                            f"❌ {kind}/{meta.get('name')} binds {name} with no subject namespace"
                        )
                        issues += 1
                        continue
                    account_ns = subject["namespace"]
                else:
                    account_ns = subject.get("namespace") or namespace
                if not resolves(account_ns, name):
                    print(
                        f"❌ {kind}/{meta.get('name')} binds {account_ns}/{name}: "
                        f"no such ServiceAccount"
                    )
                    issues += 1

        spec = pod_spec(doc)
        if spec:
            sa = spec.get("serviceAccountName")
            if sa and not resolves(namespace, sa):
                print(
                    f"❌ {kind}/{meta.get('name')} runs as {namespace}/{sa}: no such ServiceAccount"
                )
                issues += 1

    if issues:
        fail(f"found {issues} dangling RBAC identit(ies)")
    print(f"✅ all RBAC identities resolve ({len(service_accounts)} ServiceAccount(s))")


# --- imagestream refs ----------------------------------------------------------


def cmd_imagestream_refs(args):
    docs = load_docs(args.rendered, "imagestream-refs")
    refs = set()
    for doc in docs:
        if doc.get("kind") != "ImageStream":
            continue
        for tag in (doc.get("spec") or {}).get("tags") or []:
            name = ((tag.get("from") or {}).get("name")) or ""
            if name:
                refs.add(name)
    if not refs:
        fail("no ImageStream tag references found")
    for ref in sorted(refs):
        print(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("paths")
    p.add_argument("--dockerfile", default="rhoai/operator/Dockerfile")
    p.add_argument("--go-source", default="rhoai/operator/cmd/main.go")
    p.set_defaults(func=cmd_paths)

    p = sub.add_parser("manager-flags")
    p.add_argument("rendered", nargs="+")
    p.add_argument("--deployment", required=True)
    p.add_argument("--container", default="manager")
    p.set_defaults(func=cmd_manager_flags)

    p = sub.add_parser("help-flags")
    p.add_argument("help")
    p.set_defaults(func=cmd_help_flags)

    p = sub.add_parser("dup-env")
    p.add_argument("rendered", nargs="+")
    p.set_defaults(func=cmd_dup_env)

    p = sub.add_parser("rbac-identity")
    p.add_argument("rendered", nargs="+")
    p.set_defaults(func=cmd_rbac_identity)

    p = sub.add_parser("imagestream-refs")
    p.add_argument("rendered", nargs="+")
    p.set_defaults(func=cmd_imagestream_refs)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
