# Relicensing consent requests

Throttle plans to move from the MIT License to the Functional Source License,
Version 1.1, ALv2 Future License (FSL-1.1-ALv2). That change is in draft PR
#101 and will not be merged until every person below agrees, or until their
code has been rewritten or removed.

Releases up to and including 0.8.1 stay MIT forever. Nothing changes for code
already released.

How to reply: a comment on PR #101 saying "I consent to relicensing my
contributions to Throttle under FSL-1.1-ALv2" is enough. You are free to say
no. If you do, we will rewrite or remove your code before the change.

---

## João Felipe De Souza (@JohnScheuer)

Hi João,

Thank you again for your work on Throttle. Your `throttle watch` command,
`throttle diagnose` and the advisor module are still used today.

We would like to move Throttle from MIT to the Functional Source License
(FSL-1.1-ALv2). People can still use, change and self-host it for anything
except building a competing product, and each release becomes Apache 2.0 two
years after it ships. Your code that is still in the repo:

- `src/throttle/advisor.py` (the metric-to-dollar advisor)
- `src/throttle/cli.py`: the `watch` and `diagnose` command code (PRs #8, #21)
- `src/throttle/proxy.py`: the error-propagation fixes (PR #16)
- `src/throttle/benchmark.py` and `src/throttle/models.py`: small parts

(Your similarity cache from PR #9, `cache.py` and `tests/test_cache.py`, is
being removed in v0.9.0, so it is not part of this request.)

Would you be OK with your contributions being relicensed under FSL-1.1-ALv2?
If yes, a one-line comment on PR #101 is all we need. If you'd rather not, no
problem at all; just tell us and we'll rework those parts.

Thanks,
Kushagra

---

## Dhruv Jadhav (@Dhruv235)

Hi Dhruv,

Thank you for the persistent result store and the config validation. They are
still core parts of Throttle.

We would like to move Throttle from MIT to the Functional Source License
(FSL-1.1-ALv2). People can still use, change and self-host it for anything
except building a competing product, and each release becomes Apache 2.0 two
years after it ships. Your code that is still in the repo:

- `src/throttle/result_store.py` and `tests/test_result_store.py` (PR #35)
- the result store flags in `src/throttle/cli.py` (PR #35)
- the config value re-validation in `src/throttle/config.py` and
  `tests/test_config.py`
- the `server_name` manifest field (PR #29)
- the unwritable-directory test fix (PR #34) and a README fix (PR #23)

Would you be OK with your contributions being relicensed under FSL-1.1-ALv2?
If yes, a one-line comment on PR #101 is all we need. If you'd rather not, no
problem at all; just tell us and we'll rework those parts.

Thanks,
Kushagra

---

## Andrii Savchenko (@Ptico)

Hi Andrii,

Thank you for the platform-aware runtime provenance. Throttle's reports still
rely on it.

We would like to move Throttle from MIT to the Functional Source License
(FSL-1.1-ALv2). People can still use, change and self-host it for anything
except building a competing product, and each release becomes Apache 2.0 two
years after it ships. Your code that is still in the repo (PR #1):

- `src/throttle/provenance.py`
- `tests/test_benchmark.py`: the provenance tests
- small parts of `src/throttle/compare.py`, `src/throttle/cli.py`,
  `src/throttle/golden.py` and `src/throttle/benchmark.py`
- sections of `docs/REPORT_SCHEMA.md`, `docs/GOLDEN_PROTOCOL.md` and
  `docs/KNOWN_GAPS.md`

Would you be OK with your contributions being relicensed under FSL-1.1-ALv2?
If yes, a one-line comment on PR #101 is all we need. If you'd rather not, no
problem at all; just tell us and we'll rework those parts.

Thanks,
Kushagra

---

## waqasm86 (@waqasm86)

Hi,

Thank you for the Kaggle dual-T4 validation run and the validate-sim fix.

We would like to move Throttle from MIT to the Functional Source License
(FSL-1.1-ALv2). People can still use, change and self-host it for anything
except building a competing product, and each release becomes Apache 2.0 two
years after it ships. Your contributions still in the repo (PR #22):

- `validation/kaggle-dual-t4-20260827/` (the validation evidence)
- the validate-sim endpoint normalization fix in `src/throttle/cli.py`

Would you be OK with your contributions being relicensed under FSL-1.1-ALv2?
If yes, a one-line comment on PR #101 is all we need. If you'd rather not, no
problem at all; just tell us and we'll rework those parts.

Thanks,
Kushagra
