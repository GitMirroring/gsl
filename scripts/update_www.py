#!/usr/bin/env python3
"""
Build the GSL manual for www.gnu.org and stage it in a CVS checkout of the
web pages (RELEASE_CHECKLIST step 6).

  1. export doc/ of a git revision (git archive) into the work directory
     (--rev . uses the working tree's doc/ instead, for trying changes)
  2. sphinx-build -t web: HTML with equations rendered in the browser by a
     self-hosted MathJax (see the "web" section of doc/conf.py), instead
     of one PNG per equation; and the PDF manual
  3. copy MathJax into _static/mathjax/, with a LibreJS license label
  4. rsync the HTML into WWW/doc/html and the PDF into WWW/doc/latex,
     leaving the CVS directories alone; remove WWW/doc/doctrees (Sphinx's
     build cache, of no use on the web site)
  5. work out what CVS has to be told (directories and files to add, with
     -kb for binary files; files to remove) and write it as a script,
     WORKDIR/cvs-commands.sh, with many files per cvs command

Nothing is sent to the CVS server: review the summary and the generated
script, run it (it needs your Savannah ssh access), edit gsl.html, then
cvs commit and cvs tag.

MathJax: download the npm package once and pass the tarball or the
tex-svg-full.js file in it, e.g.

  curl -LO https://registry.npmjs.org/mathjax/-/mathjax-3.2.2.tgz

Example:

  scripts/update_www.py --rev release-2-9 --www ~/devel/gsl_www/gsl \\
      --mathjax ~/Downloads/mathjax-3.2.2.tgz --workdir ~/gsl-www-build
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

MATHJAX_FILE = "tex-svg-full.js"      # mathjax_path in doc/conf.py

# LibreJS (https://www.gnu.org/software/librejs/) runs a script only if it
# carries a free license label; MathJax is Apache-2.0
LIBREJS_HEAD = ("// @license magnet:?xt=urn:btih:8e4f440f4c65981c5bf93c76d35135ba5064d8b7"
                "&dn=apache-2.0.txt Apache-2.0\n")
LIBREJS_TAIL = "\n// @license-end\n"

BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".woff", ".woff2",
              ".ttf", ".eot", ".otf", ".gz", ".zip", ".pickle", ".doctree"}

CHUNK = 200     # paths per cvs command


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def run(cmd, cwd=None, logf=None):
    log("$ " + " ".join(cmd))
    with open(logf, "a") if logf else open(os.devnull, "w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit("command failed (exit %d)%s" % (r.returncode, ", see " + logf if logf else ""))


def export_doc(args, src):
    if os.path.exists(src):
        shutil.rmtree(src)
    os.makedirs(src)
    if args.rev == ".":
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
        shutil.copytree(os.path.join(top, "doc"), os.path.join(src, "doc"),
                        ignore=shutil.ignore_patterns("_build"))
        shutil.copy2(os.path.join(top, "configure.ac"), src)
        return "working tree"
    # doc/conf.py reads the version from ../configure.ac
    archive = subprocess.run(["git", "archive", args.rev, "doc", "configure.ac"],
                             stdout=subprocess.PIPE, check=True)
    subprocess.run(["tar", "-x", "-C", src], input=archive.stdout, check=True)
    return subprocess.check_output(["git", "describe", "--always", "--tags", args.rev], text=True).strip()


def install_mathjax(path, static):
    """copy tex-svg-full.js (from a file or the npm tarball) into _static/mathjax"""
    if path.endswith((".tgz", ".tar.gz")):
        with tarfile.open(path) as t:
            data = t.extractfile("package/es5/" + MATHJAX_FILE).read().decode("utf-8")
    else:
        data = open(path, encoding="utf-8").read()
    if "@license" not in data[:500]:
        data = LIBREJS_HEAD + data + LIBREJS_TAIL
    os.makedirs(os.path.join(static, "mathjax"), exist_ok=True)
    with open(os.path.join(static, "mathjax", MATHJAX_FILE), "w", encoding="utf-8") as f:
        f.write(data)


def cvs_entries(d):
    """names of the files and directories CVS knows in directory d"""
    files, dirs = set(), set()
    try:
        for line in open(os.path.join(d, "CVS", "Entries"), errors="replace"):
            parts = line.rstrip("\n").split("/")
            if line.startswith("D/") and len(parts) > 1:
                dirs.add(parts[1])
            elif line.startswith("/") and len(parts) > 2 and not parts[2].startswith("-"):
                files.add(parts[1])
    except OSError:
        pass
    return files, dirs


def cvs_plan(www, top):
    """(new dirs, new binary files, new text files, removed files) under www/top"""
    new_dirs, add_bin, add_txt, remove = [], [], [], []
    for d, subdirs, files in os.walk(os.path.join(www, top)):
        subdirs[:] = sorted(s for s in subdirs if s != "CVS")
        rel = os.path.relpath(d, www)
        known, _ = cvs_entries(d)
        if not os.path.isdir(os.path.join(d, "CVS")) and rel != ".":
            new_dirs.append(rel)
        for f in sorted(files):
            if f not in known:
                p = os.path.join(rel, f)
                (add_bin if os.path.splitext(f)[1].lower() in BINARY_EXT else add_txt).append(p)
        for f in sorted(known):
            if not os.path.exists(os.path.join(d, f)):
                remove.append(os.path.join(rel, f))
    return new_dirs, add_bin, add_txt, remove


def write_cvs_script(path, www, new_dirs, add_bin, add_txt, remove):
    def chunks(cmd, paths):
        for i in range(0, len(paths), CHUNK):
            yield cmd + " " + " ".join("'%s'" % p for p in paths[i:i + CHUNK])
    lines = ["#!/bin/sh", "# generated by scripts/update_www.py; run, then cvs commit",
             "set -e", "cd '%s'" % www, "export CVS_RSH=${CVS_RSH:-ssh}", ""]
    # parents before children: os.walk order already is
    lines += ["# new directories"] + list(chunks("cvs -q add", new_dirs)) + [""]
    lines += ["# new binary files"] + list(chunks("cvs -q add -kb", add_bin)) + [""]
    lines += ["# new text files"] + list(chunks("cvs -q add", add_txt)) + [""]
    lines += ["# files no longer in the manual"] + list(chunks("cvs -q remove", remove)) + [""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    os.chmod(path, 0o755)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", required=True, help="git revision of doc/ to build (e.g. release-2-9), or . for the working tree")
    ap.add_argument("--www", required=True, help="CVS checkout of the web pages (the directory containing gsl.html)")
    ap.add_argument("--mathjax", required=True, help="MathJax 3 npm tarball (mathjax-3.x.y.tgz) or its es5/" + MATHJAX_FILE)
    ap.add_argument("--workdir", default="www-build", help="build directory (default ./www-build)")
    ap.add_argument("-j", "--jobs", default="3", help="sphinx-build parallel jobs (default 3)")
    ap.add_argument("--no-pdf", action="store_true", help="do not build or update the PDF manual")
    ap.add_argument("--allow-dev", action="store_true", help="allow a development version (e.g. 2.9+) in AC_INIT")
    args = ap.parse_args()

    www = os.path.abspath(os.path.expanduser(args.www))
    if not os.path.isfile(os.path.join(www, "gsl.html")) or not os.path.isdir(os.path.join(www, "CVS")):
        sys.exit("%s is not a CVS checkout of the GSL web pages (no gsl.html or CVS/)" % www)
    work = os.path.abspath(os.path.expanduser(args.workdir))
    os.makedirs(work, exist_ok=True)
    logf = os.path.join(work, "build.log")
    open(logf, "w").close()

    src = os.path.join(work, "src")
    what = export_doc(args, src)
    m = re.search(r"AC_INIT\(\[gsl\],\s*\[([^\]]+)\]", open(os.path.join(src, "configure.ac")).read())
    version = m.group(1) if m else "?"
    if not re.match(r"^\d+\.\d+(\.\d+)?$", version) and not args.allow_dev:
        sys.exit("%s has version %s, not a release: use the release revision (or --allow-dev)" % (what, version))
    log("building the manual for GSL %s from %s (log: %s)" % (version, what, logf))
    doc = os.path.join(src, "doc")
    out = os.path.join(work, "out")
    if os.path.exists(out):
        shutil.rmtree(out)
    # -d: keep the doctrees (build cache) out of the published html
    run(["sphinx-build", "-t", "web", "-b", "html", "-j", args.jobs, "-d", os.path.join(out, "doctrees"),
         doc, os.path.join(out, "html")], logf=logf)
    if os.path.isdir(os.path.join(out, "html", "_images", "math")):
        sys.exit("doc/conf.py of %s has no 'web' section (equations were rendered as PNGs): "
                 "use a later revision" % what)
    install_mathjax(os.path.expanduser(args.mathjax), os.path.join(out, "html", "_static"))
    if not args.no_pdf:
        run(["sphinx-build", "-M", "latexpdf", doc, os.path.join(out, "pdf")], logf=logf)

    warnings = [l for l in open(logf, errors="replace") if "WARNING" in l or "ERROR" in l]
    if warnings:
        log("%d Sphinx warnings/errors, e.g.:" % len(warnings))
        for l in warnings[:10]:
            print("    " + l.rstrip())

    log("staging into %s" % www)
    run(["rsync", "-a", "--delete", "--exclude", "CVS/",
         os.path.join(out, "html") + "/", os.path.join(www, "doc", "html") + "/"])
    if not args.no_pdf:
        os.makedirs(os.path.join(www, "doc", "latex"), exist_ok=True)
        shutil.copy2(os.path.join(out, "pdf", "latex", "gsl-ref.pdf"), os.path.join(www, "doc", "latex"))
    doctrees = os.path.join(www, "doc", "doctrees")
    if os.path.isdir(doctrees):
        for d, subdirs, files in os.walk(doctrees):
            if os.path.basename(d) != "CVS" and "/CVS/" not in d + "/":
                for f in files:
                    os.remove(os.path.join(d, f))

    new_dirs, add_bin, add_txt, remove = cvs_plan(www, "doc")
    script = os.path.join(work, "cvs-commands.sh")
    write_cvs_script(script, www, new_dirs, add_bin, add_txt, remove)

    images = sum(1 for p in remove if "/_images/math/" in p)
    print()
    print("Web manual staged from %s in %s/doc" % (what, www))
    print("  new directories:   %d" % len(new_dirs))
    print("  new files:         %d (%d binary, added with -kb)" % (len(add_bin) + len(add_txt), len(add_bin)))
    print("  removed files:     %d (%d equation images, %d doctrees)"
          % (len(remove), images, sum(1 for p in remove if p.startswith("doc/doctrees/"))))
    print()
    print("Next:")
    print("  1. look at the result:  firefox %s/doc/html/index.html" % www)
    print("  2. register the changes with CVS:  sh %s" % script)
    print("  3. edit %s/gsl.html (version, release date)" % www)
    print("  4. cd %s && cvs -nq update  (dry run: should list only M/A/R lines), then" % www)
    print("     cvs commit -m 'manual for GSL X.Y' && cvs tag release-X-Y")


if __name__ == "__main__":
    main()
