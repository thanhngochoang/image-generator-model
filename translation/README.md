# Translation models

The models that Stream Player translates subtitles into Vietnamese with, and the list that tells apps which ones there are.
Apps read the list once a day: a new language or a better model needs no new version of an app.

    https://github.com/thanhngochoang/image-generator-model/releases/download/translation-models-v1/models.json

| File | |
|---|---|
| `list.json` | Version, languages, and the order of the models: the first one that fits is used |
| `models/<id>.json` | One model: languages, kind, licence, source, and the files with their SHA-256 |
| `tests/<code>.json` | At least 30 spoken lines with a Vietnamese translation, and the lowest chrF++ that passes |
| `build.py` | Puts all of it in one `models.json` |
| `convert.py` | Makes a model of Hugging Face ready for the apps |
| `release.sh` | Runs all checks, and publishes with `--publish` |

## Add a model

1. `translation/release.sh` once, which also gets `build/model-check`. Then `convert.py`, and do the steps that it prints.
2. A language that is new needs an entry in `list.json`, with its names and the ranges of its letters (`letters`; those that it shares with
   others go in `shared_letters`), and `tests/<code>.json`. Set `lowest` about 3 points under the first result.
3. Open a pull request. GitHub runs the checks. After it is merged, start the workflow **Translation models** by hand to publish.

A model never changes: other files need another `id`. To replace one, give the new one `"replaces": ["old-id"]` and the old one
`"retired": true`. Apps go on using the old one until the user has downloaded the new one, and then delete it. The old one stays in the list.

**One model for several languages** has all of them in `from`. It is downloaded once. Models for a single language come first in `list.json`,
as they are mostly better and smaller. A model may also write another language than Vietnamese if a second one goes on from there.

## What is checked

- The apps can use every entry: kind of model (`marian` or `t5`), addresses, names, SHA-256.
- Quality: chrF++ of the test lines, the same as in sacreBLEU, is not below `lowest`.
- No line stays untranslated, repeats itself or keeps letters of its language. Each line is recognised as its language.
- Speed: at most 3 times the time of the English model for one line, on the same computer. Size: at most 400 MB.

`model-check` runs the models with the same code as the app. Its source is not public; the program is in the release that `model-check.release`
names, and its SHA-256 is in `model-check.sha256`.
