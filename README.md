# mazapataa.github.io

My personal page: a short academic site with a live N-body background, built by GitHub Pages with plain Jekyll.

Run it locally (Ruby 3.3, see https://pages.github.com/versions.json):

    /opt/homebrew/opt/ruby@3.3/bin/bundle install
    /opt/homebrew/opt/ruby@3.3/bin/bundle exec jekyll serve   # http://localhost:4000
Edit content in `_data/*.yml` (profile, papers, code, education, news, talks); an item with `todo:` shows in dashed red.
Layout: `_layouts/default.html` and `_includes/sections/`; style and scripts: `assets/`. The design reference is `_design/`.
