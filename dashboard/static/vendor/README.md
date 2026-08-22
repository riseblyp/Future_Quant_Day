# Vendored third-party assets

Files here are **not** written by this project. They are checked in so the
dashboard has no runtime dependency on any external host: it must work on an
air-gapped machine, and a trading dashboard should not be executing JavaScript
fetched from a CDN at page load.

## `pretext.bundle.mjs`

| | |
|---|---|
| Package | `@chenglou/pretext` |
| Version | 0.0.8 |
| License | MIT — see `pretext.LICENSE` |
| Upstream | https://github.com/chenglou/pretext |
| Source of this file | `https://esm.sh/@chenglou/pretext@0.0.8/es2020/pretext.bundle.mjs` |
| SHA-256 | `6ee1d727d23d4284d6fd41dfa7adcc5f51f8fea9c9bb11846b9049094fcca688` |

Used by `../fancy_text.js` for variable-width line layout (text reflowing
around moving obstacles on a canvas). This is the pre-bundled ES2020 build with
every dependency inlined — verified to contain no `import`/`from` statements, so
it resolves entirely offline.

To update: fetch the same URL at the new version, replace the file, refresh the
version and hash above, and re-check that the bundle still has no external
imports.
