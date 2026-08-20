# Publication checklist

Before making the repository public:

- Confirm the program and contributors authorize publication of the AoA and
  RANS automation.
- Select a code license and replace the conservative root and Beta license
  notices. Do not apply that code license to the NASA-origin geometry.
- Confirm the desired author list, acknowledgements, repository name, and
  citation metadata.
- Decide whether the historical, external `t = 0.6 s` RANS checkpoint will be
  hosted separately. It must remain outside this source-only repository.
- Run `python tools/verify_source_repo.py`, the Python tests, and a clean-clone
  plan-only AoA smoke test.
- Review `git status` and `git ls-files` before the first public push.

Keeping the repository private while these decisions are pending is the safest
default.
