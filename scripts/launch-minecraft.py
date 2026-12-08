#!/usr/bin/env python3
"""Launch one ElyPrismLauncher instance directly, without the launcher UI.

The launcher's own Qt process is the flakiest part of the emulated stack, so
this reconstructs the JVM command from the launcher's metadata instead:

  * every component in the instance's mmc-pack.json is resolved from
    ~/.local/share/ElyPrismLauncher/meta/<uid>/<version>.json
  * libraries come from .../libraries, filtered with the Mojang rule format
    (os.name linux-arm64 / linux, os.arch arm64)
  * LWJGL natives are extracted and flattened into a cache directory
  * the game runs under phoenix with the aarch64 rootfs

Usage: scripts/launch-minecraft.py [--trace] [instance-name]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile

SHARE = os.path.expanduser("~/.local/share/ElyPrismLauncher")
ROOTFS = os.path.expanduser("~/phoenix")
NATIVES = os.path.expanduser("~/.cache/phoenix-emu/mc-natives")
JAVA = "/usr/lib/jvm/java-25-openjdk-arm64/bin/java"

# OS identity used for rule matching: Prism encodes arm64 Linux as
# "linux-arm64" in os.name for the native classifiers.
OS_NAMES = ("linux", "linux-arm64")
OS_ARCHES = ("arm64", "aarch64")


def rule_matches(rule):
    os_ = rule.get("os") or {}
    name = os_.get("name")
    arch = os_.get("arch")
    if name is not None and name not in OS_NAMES:
        return False
    if arch is not None and arch not in OS_ARCHES:
        return False
    return True


def allowed(lib):
    rules = lib.get("rules")
    if not rules:
        return True
    result = False
    for rule in rules:
        if rule_matches(rule):
            result = rule.get("action") == "allow"
    return result


def maven_path(name):
    parts = name.split(":")
    group, artifact, version = parts[0], parts[1], parts[2]
    classifier = parts[3] if len(parts) > 3 else None
    fname = f"{artifact}-{version}" + (f"-{classifier}" if classifier else "") + ".jar"
    return "/".join(group.split(".")) + f"/{artifact}/{version}/{fname}"


def components(instance):
    pack = json.load(open(os.path.join(instance, "mmc-pack.json")))
    out = []
    for component in pack["components"]:
        uid, version = component["uid"], component["version"]
        path = os.path.join(SHARE, "meta", uid, version + ".json")
        if os.path.exists(path):
            out.append(path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance", nargs="?", default="Fabulously Optimized")
    parser.add_argument("--trace", action="store_true", help="phoenix --trace")
    args = parser.parse_args()
    instance = os.path.join(SHARE, "instances", args.instance)
    if not os.path.isdir(instance):
        sys.exit(f"no instance at {instance}")

    classpath, natives = [], []
    main_class, game_template, jvm_args, main_jar = None, None, [], None
    for path in components(instance):
        data = json.load(open(path))
        main_class = data.get("mainClass") or main_class
        game_template = data.get("minecraftArguments") or game_template
        jvm_args += data.get("+jvmArgs") or []
        if data.get("mainJar"):
            # The ":client" classifier is part of the jar name.
            main_jar = maven_path(data["mainJar"]["name"])
        for lib in data.get("libraries", []):
            name = lib.get("name", "")
            if not allowed(lib):
                continue
            full = os.path.join(SHARE, "libraries", maven_path(name))
            if "natives" in name:
                if "linux-arm64" in name:
                    natives.append(full)
                continue
            if os.path.exists(full):
                classpath.append(full)

    main_jar_path = os.path.join(SHARE, "libraries", main_jar or "")
    if main_jar and os.path.exists(main_jar_path):
        classpath.insert(0, main_jar_path)

    os.makedirs(NATIVES, exist_ok=True)
    for jar in natives:
        if not os.path.exists(jar):
            continue
        with zipfile.ZipFile(jar) as archive:
            for member in archive.namelist():
                if member.endswith(".so"):
                    with archive.open(member) as src, open(
                        os.path.join(NATIVES, os.path.basename(member)), "wb"
                    ) as dst:
                        shutil.copyfileobj(src, dst)

    substitutions = {
        "auth_player_name": "111",
        "version_name": "26.3",
        "game_directory": os.path.join(instance, "minecraft"),
        "assets_root": os.path.join(SHARE, "assets"),
        "assets_index_name": "34",
        "auth_uuid": "0",
        "auth_access_token": "0",
        "version_type": "release",
        "user_type": "legacy",
    }
    game_args = game_template or ""
    for key, value in substitutions.items():
        game_args = game_args.replace("${" + key + "}", value)

    cmd = [
        JAVA,
        "-Xmx2G",
        "-Djava.library.path=" + NATIVES,
        "-Dminecraft.launcher.brand=elyprismlauncher",
    ]
    # Fabric's game provider takes the game jar from these properties; without
    # them it refuses to start even when the jar is on the class path.
    if main_jar and os.path.exists(main_jar_path):
        cmd += [
            "-Dfabric.gameJarPath=" + main_jar_path,
            "-Dfabric.gameJarPath.client=" + main_jar_path,
            "-Dfabric-loader:inputGameJar=" + main_jar_path,
        ]
    cmd += jvm_args + ["-cp", ":".join(classpath), main_class] + game_args.split()

    phoenix = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/phoenix")
    argv = [phoenix, "--quiet", "--rootfs", ROOTFS]
    if args.trace:
        argv[1] = "--trace"
    argv += cmd
    print(" ".join(argv[:6]) + f" ... ({len(classpath)} classpath entries)")
    os.execv(phoenix, argv)


if __name__ == "__main__":
    main()
