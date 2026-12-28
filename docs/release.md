# Release guide

A release is one run of the [release workflow](../.github/workflows/release.yml). It starts when a version tag is pushed and stops twice for approval. Merging to `main` never publishes anything.

## Set up once

Do this before the first tag. The workflow refuses to start while a reviewer is missing.

1. In the repository settings, create the environments `testpypi` and `pypi`. Give both a required reviewer and limit them to tags that match `v*`.
2. Add a pending Trusted Publisher on [TestPyPI](https://test.pypi.org/manage/account/publishing/) and on [PyPI](https://pypi.org/manage/account/publishing/):

   | Field | Value |
   | --- | --- |
   | Project | `kaiwen-quantization` |
   | Owner | `kaiwen-technologies` |
   | Repository | `kaiwen-quantization` |
   | Workflow | `release.yml` |
   | Environment | `testpypi` or `pypi` |

3. Protect `main` and tags that match `v*`, so that only maintainers can change them.

No API tokens are needed. Do not create any.

## Release a version

1. In a pull request, set `__version__` in `src/kaiwen_quantization/__init__.py` and replace "(unreleased)" in `CHANGELOG.md` with the date, for example `## 0.1.0 (2027-01-15)`.
2. After it is merged and green, tag that commit on `main`:

   ```bash
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

3. The workflow repeats all tests and audits, then builds the wheel and sdist once.
4. Approve `testpypi`. The files are uploaded there, downloaded again, compared with the build, and tested on Windows and Linux.
5. Approve `pypi`. The same files go to PyPI and to a GitHub release with their checksums.
6. Update the installation instructions in `README.md`, the website and the notebooks to use PyPI.

## When something goes wrong

- **Before PyPI:** fix the problem and release a new version. TestPyPI does not accept the same version twice.
- **After PyPI:** never replace files. Yank the version on PyPI, fix the problem and publish the next patch version.

## Documentation website

The [documentation workflow](../.github/workflows/docs.yml) publishes `main` once GitHub Pages is enabled.

1. In the Pages settings, choose "GitHub Actions" as the source and enter `quantization.kaiwen.com.tr` as the custom domain.
2. At the DNS provider, add a `CNAME` record from `quantization` to `kaiwen-technologies.github.io`.
3. When the DNS check succeeds, turn on "Enforce HTTPS".
4. Start the workflow by hand once, or merge a change.

The site expects to be at the root of its domain. It does not work at `kaiwen-technologies.github.io/kaiwen-quantization`.
