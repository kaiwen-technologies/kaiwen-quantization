# Release guide

Publishing is automatic. When `main` contains a version that has no tag yet and a dated entry in `CHANGELOG.md`, the [release workflow](../.github/workflows/release.yml) tests, packages and publishes it. Any other push to `main` publishes nothing except the website.

## Set up once

PyPI and TestPyPI are separate sites with separate accounts. On each of them:

1. Create an account and turn on two-factor authentication.
2. Open the publishing page of [PyPI](https://pypi.org/manage/account/publishing/) or [TestPyPI](https://test.pypi.org/manage/account/publishing/) and add a pending publisher for GitHub:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `kaiwen-quantization` |
   | Owner | `kaiwen-technologies` |
   | Repository name | `kaiwen-quantization` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` on PyPI, `testpypi` on TestPyPI |

The project is created by the first upload. No API tokens are needed. Do not create any.

There is no manual approval, so whoever can push to `main` can publish. Protect the branch. To add an approval later, set a required reviewer on the `pypi` environment in the repository settings.

## Release a version

1. Describe the changes under a heading such as `## 0.1.1 (unreleased)` in `CHANGELOG.md`.
2. Set the version and the date:

   ```bash
   uv run python scripts/prepare_release.py 0.1.1
   ```

3. Commit, and merge into `main`.

The workflow then runs these steps, and stops at the first failure:

1. All tests and security checks
2. Build the wheel and sdist once
3. Upload to TestPyPI, download again, compare, and test on Windows and Linux
4. Upload the same files to PyPI
5. Create the tag and the GitHub release with the same files

For the first release, also change the installation instructions in `README.md`, the website and the notebooks to use PyPI.

## When something goes wrong

- **Before the PyPI upload:** if the cause was temporary, choose "Re-run failed jobs". Otherwise fix the problem and use a new version, because TestPyPI keeps the old files.
- **After the PyPI upload:** never replace files. Yank the version on PyPI and publish the next patch version.

## Documentation website

The [documentation workflow](../.github/workflows/docs.yml) publishes the website after every push to `main`.

1. In the Pages settings, choose "GitHub Actions" as the source and enter `quantization.kaiwen.com.tr` as the custom domain.
2. At the DNS provider, add a `CNAME` record from `quantization` to `kaiwen-technologies.github.io`. On Cloudflare, set it to "DNS only", or GitHub cannot create the certificate.
3. When the DNS check succeeds, turn on "Enforce HTTPS".

The site expects to be at the root of its domain. It does not work at `kaiwen-technologies.github.io/kaiwen-quantization`.
