# Feature Binner

Утилита для преобразования числового признака в категориальный по диапазонам (через `pandas.cut` или `numpy.select`) и визуализации распределения категорий.

## Возможности
- Загрузка данных:
  - встроенный датасет `sklearn.datasets.load_diabetes`
  - локальные файлы (`.csv`, `.json`)
- Создание категориального признака:
  - фиксированные границы (`--fixed-edges`)
  - квантильные границы (`--quantiles`)
  - автогенерация или задание меток (`--labels`)
- Методы категоризации:
  - `cut` — с помощью `pandas.cut`
  - `select` — с помощью `numpy.select`
- Визуализация:
  - bar plot распределения категорий
  - сохранение графика (`--save-plot`)
- Сохранение результата (`--save-csv`)

## Установка
```bash
pip install -r requirements.txt
```

## Использование

### Пример 1. По умолчанию (датасет diabetes, признак `bmi`)
```bash
python feature_binner.py
```

### Пример 2. Фиксированные границы
```bash
python feature_binner.py   --source file --input-path data.csv --column value   --fixed-edges "-inf,30,70,inf"   --labels "низкий,средний,высокий"   --method cut   --save-csv out.csv   --save-plot out.png
```

### Пример 3. Квантильные бины
```bash
python feature_binner.py   --quantiles "0,0.25,0.5,0.75,1"   --labels "Q1,Q2,Q3,Q4"
```

## Аргументы CLI
| Аргумент        | Описание |
|-----------------|----------|
| `--source`      | Источник данных: `sklearn_diabetes` (по умолчанию) или `file` |
| `--input-path`  | Путь к файлу (обязательно при `--source file`) |
| `--column`      | Имя числового столбца для биннинга (по умолчанию `bmi`) |
| `--method`      | Метод категоризации: `cut` или `select` |
| `--fixed-edges` | Явные границы интервалов, напр. `-inf,30,70,inf` |
| `--quantiles`   | Квантили, напр. `0,0.33,0.66,1` |
| `--labels`      | Список меток категорий, напр. `"низкий,средний,высокий"` |
| `--out-col`     | Имя нового столбца (по умолчанию `<column>_category`) |
| `--save-csv`    | Путь для сохранения таблицы с категориями |
| `--save-plot`   | Путь для сохранения графика |
| `--title`       | Заголовок графика |

## Зависимости
- Python >= 3.9  
- numpy >= 1.23  
- pandas >= 1.5  
- matplotlib >= 3.5  
- scikit-learn >= 1.1  

---
