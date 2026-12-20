# SlimeVolley RL

[Профиль Kaggle](https://www.kaggle.com/anntany) · [Отчёт](report.pdf) · [Посылка](submission.csv)

## Как воспроизвести посылку

Создайте рядом с `run.py` папку `official`. Скопируйте в неё четыре файла из [набора данных соревнования](https://www.kaggle.com/competitions/slimevolley-rl-cu2026/data) — `episodes.csv`, `volley_env.py`, `volley_task.py` и `opponent_policies.py`.

Запустите команды из папки проекта в окружении с Python 3.12.

```bash
python -m pip install -r requirements.txt
python run.py --mode submit --workers 8 --output reproduced.csv
cmp submission.csv reproduced.csv
```

Скрипт загружает `agent_weights.npz`, играет 1000 матчей и повторно проигрывает записанные действия. Во всех матчах разность очков должна быть +5. Если файлы совпадают, `cmp` ничего не выводит.

## Как повторить обучение

```bash
python train.py --rounds 20 --population 40
python run.py --mode tune --candidate 2 --workers 8 --checkpoint retrained.npz
python run.py --mode submit --checkpoint retrained.npz --workers 8 --output retrained.csv
```

Вариант `2` соответствует настройкам итогового агента. Он проверяет до 168 вариантов на 400 кадров вперёд. Новые веса и посылка сохраняются отдельно от исходных файлов.
