"""Крок 1. Завантаження даних.

- Відгуки про ресторани з top20.ua, зібрані в репозиторії github.com/Andrew-Chrom/SentimentAnalysis.
- Корпус БРУК (github.com/brown-uk/corpus) — українські тексти з ручною лематизацією.

Чому завантажуємо скриптом, а не кладемо файли в репозиторій: дані мають власних авторів,
а відгуки — це тексти користувачів сайту. Скрипт фіксує джерело і дозволяє будь-кому відтворити проєкт.
"""
# Багаторядковий рядок-документація (docstring) модуля: пояснює, що це крок 1, які дані завантажуємо і чому саме скриптом.

import io
# Імпортуємо модуль io — потрібен для роботи з даними в пам'яті (BytesIO).

import sys
# Імпортуємо модуль sys — потрібен, щоб змінювати шлях пошуку модулів Python.

import zipfile
# Імпортуємо модуль zipfile — для розпакування ZIP-архівів.

import urllib.request
# Імпортуємо urllib.request — для завантаження файлів з інтернету за URL.

from pathlib import Path
# Імпортуємо клас Path з pathlib — зручна робота з шляхами до файлів і папок.


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Додаємо в початок sys.path батьківську папку поточного файлу,
# щоб можна було імпортувати config.py з кореня проєкту.

from config import DATA_RAW, REVIEWS_URL, BRUK_ZIP_URL
# Імпортуємо з config.py три змінні:
# DATA_RAW — шлях до папки з сирими даними,
# REVIEWS_URL — посилання на CSV з відгуками,
# BRUK_ZIP_URL — посилання на ZIP-архів корпусу БРУК.


def download(url: str) -> bytes:
    # Оголошуємо функцію download, яка приймає рядок URL і повертає байти.
    print(f"завантажую {url}")
    # Друкуємо повідомлення, який саме URL зараз завантажується.
    with urllib.request.urlopen(url, timeout=300) as r:
        # Відкриваємо URL з таймаутом 300 секунд (5 хвилин) і отримуємо відповідь.
        return r.read()
        # Читаємо весь вміст відповіді як байти і повертаємо їх.


reviews_path = DATA_RAW / "reviews.csv"
# Формуємо повний шлях до файлу reviews.csv у папці DATA_RAW.

if not reviews_path.exists():
    # Перевіряємо: якщо файл ще не існує на диску...
    reviews_path.write_bytes(download(REVIEWS_URL))
    # ...то завантажуємо його за REVIEWS_URL і записуємо байти у файл.

print("відгуки:", reviews_path, reviews_path.stat().st_size // 1024, "КБ")
# Друкуємо шлях до файлу відгуків і його розмір у кілобайтах.


bruk_dir = DATA_RAW / "bruk"
# Формуємо шлях до папки bruk всередині DATA_RAW.

if not (bruk_dir / "disambig").exists():
    # Перевіряємо: якщо папки disambig ще немає...
    z = zipfile.ZipFile(io.BytesIO(download(BRUK_ZIP_URL)))
    # ...то завантажуємо ZIP-архів БРУК у пам'ять і відкриваємо його як ZipFile.
    # Беремо лише disambig: там XML з лемами, які розмітили люди (~60 МБ)
    # Коментар: беремо тільки папку disambig, бо там XML-файли з ручною лематизацією.
    for info in z.infolist():
        # Перебираємо всі файли/папки всередині ZIP-архіву.
        if "/data/disambig/" in info.filename and info.filename.endswith(".xml"):
            # Беремо тільки ті файли, що лежать у /data/disambig/ і мають розширення .xml.
            target = bruk_dir / "disambig" / Path(info.filename).name
            # Формуємо шлях, куди збережемо файл (тільки ім'я файлу, без вкладених папок).
            target.parent.mkdir(parents=True, exist_ok=True)
            # Створюємо папку disambig (і батьківські, якщо треба), якщо її ще немає.
            target.write_bytes(z.read(info))
            # Читаємо вміст файлу з архіву і записуємо його на диск.

print("БРУК:", len(list((bruk_dir / "disambig").glob("*.xml"))), "файлів")
# Друкуємо, скільки XML-файлів опинилося в папці disambig.