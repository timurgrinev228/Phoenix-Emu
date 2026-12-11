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
import glob
import hashlib
import json
import os
import shutil
import shlex
import subprocess
import sys
import tempfile
import urllib.request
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

    # Mojang's Linux metadata has no arm64 FreeType artifact: the only
    # lwjgl-freetype-natives-linux entry points at an x86-64 jar, while the
    # class still carries the SHA-1 of the official arm64 build. LWJGL loads
    # `freetype` through its own loader and verifies that hash, so use the
    # upstream arm64 native instead of the distribution's libfreetype (which
    # also has a soname the loader does not ask for).
    freetype = os.path.join(NATIVES, "libfreetype.so")
    ft_jar = next(
        (
            p
            for p in classpath
            if os.path.basename(p).startswith("lwjgl-freetype-")
            and "natives" not in os.path.basename(p)
        ),
        None,
    )
    want = None
    if ft_jar:
        with zipfile.ZipFile(ft_jar) as archive:
            try:
                want = (
                    archive.read(
                        "META-INF/linux/arm64/org/lwjgl/freetype/libfreetype.so.sha1"
                    )
                    .decode()
                    .strip()
                )
            except KeyError:
                pass

    def freetype_ok():
        if not os.path.exists(freetype):
            return False
        if not want:
            return True
        with open(freetype, "rb") as handle:
            return hashlib.sha1(handle.read()).hexdigest() == want

    if not freetype_ok():
        base = "3.4.3"
        if ft_jar:
            parts = os.path.basename(ft_jar).removesuffix(".jar").split("-")
            if len(parts) > 2:
                base = parts[2]
        url = (
            f"https://build.lwjgl.org/release/{base}/bin/lwjgl-freetype/"
            "lwjgl-freetype-natives-linux-arm64.jar"
        )
        try:
            with tempfile.NamedTemporaryFile(suffix=".jar", delete=False) as tmp:
                with urllib.request.urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, tmp)
                tmp_path = tmp.name
            with zipfile.ZipFile(tmp_path) as archive:
                member = next(
                    n for n in archive.namelist() if n.endswith("/libfreetype.so")
                )
                with archive.open(member) as src, tempfile.NamedTemporaryFile(
                    dir=NATIVES, suffix=".so", delete=False
                ) as dst:
                    shutil.copyfileobj(src, dst)
                    staged = dst.name
            os.replace(staged, freetype)
            os.unlink(tmp_path)
        except Exception as error:
            print(f"warning: could not fetch arm64 FreeType: {error}", file=sys.stderr)
            if not os.path.exists(freetype):
                candidates = sorted(
                    glob.glob(
                        os.path.join(ROOTFS, "usr/lib/*-linux-gnu/libfreetype.so.6*")
                    )
                )
                if candidates:
                    shutil.copyfile(candidates[-1], freetype)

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
    # Split the template before substitution: a substituted value (the game
    # directory has a space in "Fabulously Optimized") must stay one argv
    # element even though the template token itself is unquoted.
    game_argv = []
    for token in shlex.split(game_template or ""):
        for key, value in substitutions.items():
            token = token.replace("${" + key + "}", value)
        game_argv.append(token)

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
    cmd += jvm_args + ["-cp", ":".join(classpath), main_class] + game_argv

    phoenix = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/phoenix")
    argv = [phoenix, "--quiet", "--rootfs", ROOTFS]
    # glibc resolves memcpy/memchr with IFUNCs that pick SVE routines when
    # AT_HWCAP advertises SVE. The translator has no SVE emitter, so one call
    # into such a routine kills the thread at the first `str za`/`addsvl`.
    # AppImages already set this in run_image; a plain JVM launch does not.
    os.environ.setdefault("PHOENIX_NO_SVE", "1")
    if args.trace:
        argv[1] = "--trace"
    argv += cmd
    print(" ".join(argv[:6]) + f" ... ({len(classpath)} classpath entries)")
    # Mods and crash handlers write `config/`, `logs/` and `local/` relative to
    # the working directory. Minecraft's working directory is the instance's
    # `minecraft/` folder, not wherever the launcher was started from.
    os.chdir(substitutions["game_directory"])
    os.execv(phoenix, argv)


if __name__ == "__main__":
    main()
