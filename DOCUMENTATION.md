# Building the documentation

Run these commands from the SIT-KIT root in a POSIX shell. The build uses
[Zensical](https://zensical.org/docs/setup/basics/) in a disposable virtual
environment. It needs no project installation, MBP, FFmpeg or study data.

## Create the docs environment

```sh
work=$(mktemp -d)
python3.12 -m venv "$work/tools"
"$work/tools/bin/python" -m pip install "zensical==0.1.7"
```

## Build the four pages

Keep the same shell so `$work` points to the temporary directory. Copy eight
inputs there, including the runnable example as a download from its single
source in `examples/`. All generated files and build caches stay outside Git.

```sh
(
  set -e
  mkdir -p "$work/project/docs/assets" "$work/build/site/sit-kit"
  cp zensical.toml "$work/project/"
  cp docs/index.md docs/getting-started.md docs/normalization.md docs/extraction.md "$work/project/docs/"
  cp docs/assets/mark.svg docs/assets/handbook.css examples/normalize_dataset.py "$work/project/docs/assets/"
  cd "$work/project"
  "$work/tools/bin/zensical" build --clean --strict
  cd site
  cp -R index.html getting-started normalization extraction search.json assets "$work/build/site/sit-kit/"
)
```

The [strict build](https://zensical.org/docs/usage/build/) checks the staged
Markdown and configuration. Serve only the selected pages, search data
and local assets. Zensical’s default error page assumes the domain root
and the generated sitemap is empty without a canonical host. Both stay
outside this project-path preview.

## Preview on loopback

```sh
"$work/tools/bin/python" -B -m http.server 8742 --bind 127.0.0.1 --directory "$work/build/site"
```

Open [the local preview](http://127.0.0.1:8742/sit-kit/). Follow the overview
links to all three guides. Search for `override` and `check-audio`, copy the
example command and inspect the review table at phone width. Stop the
server with Ctrl+C. Repeat the build after edits. Use a fresh temporary
directory when the file list changes.

Keep page labels and palette choices in `zensical.toml`, content in `docs/`
and visual tokens in `docs/assets/handbook.css`. Check the navigation, copy
buttons, table scrolling and both palettes again after a theme upgrade.

## Publish the reviewed handbook

The [Pages workflow](.github/workflows/docs.yml) runs manually on the repository’s
default branch. It builds from the same eight inputs and uploads the four pages,
search index, example and required theme assets. GitHub supplies the `/sit-kit/`
prefix, so `index.html` sits at the artifact root.

1. Confirm the handbook and example are approved for public access. If Pages
   is available, choose **Settings → Pages → Build and deployment → Source →
   GitHub Actions**. Keep repository visibility unchanged.
2. Once the reviewed workflow and sources are on the default branch, select
   **Actions → Publish SIT-KIT handbook → Run workflow** on that branch.
3. Open the deployment URL signed out. Check all four pages, search for
   `output-qc` and `check-audio`, check the separate private Copy buttons and
   compare the example download with the source. Add the verified URL to the
   README alongside the Markdown link only after these checks pass.
