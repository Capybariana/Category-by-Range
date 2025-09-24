from __future__ import annotations

import os

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_SOURCE = "sklearn_diabetes"
DEFAULT_COLUMN = "bmi"
DEFAULT_METHOD = "cut"
DEFAULT_TITLE = "Распределение категорий"
SUPPORTED_EXTS = {".csv", ".json"}


@dataclass(frozen=True)
class BinSpec:
    """
    Описание границ для категоризации.

    Args:
        edges (Tuple[float, ...]): Строго возрастающие границы бинов (len >= 2).
        labels (Tuple[str, ...]): Метки категорий, размер = len(edges) - 1.
    """

    edges: Tuple[float, ...]
    labels: Tuple[str, ...]


def _parse_edges_fixed(values: str) -> Tuple[float, ...]:
    """
    Преобразует строку вида "-inf,30,70,inf" в кортеж чисел.

    Args:
        values (str): Список границ через запятую. Поддерживаются значения 'inf',
                      '-inf'.

    Returns:
        Tuple[float, ...]: Кортеж числовых границ.

    Raises:
        ValueError: Если границ меньше двух или последовательность не строго
                    возрастающая.
    """

    def _to_num(s: str) -> float:
        s = s.strip().lower()
        if s in {"inf", "+inf", "infinity"}:
            return float("inf")
        if s in {"-inf", "-infinity"}:
            return float("-inf")
        return float(s)

    parts = tuple(_to_num(x) for x in values.split(","))
    if len(parts) < 2:
        raise ValueError("Нужно минимум 2 значения для границ бинов.")
    if not np.all(np.diff(parts) > 0):
        raise ValueError("Границы бинов должны строго возрастать.")
    return parts


def _parse_quantiles(qs: str) -> Tuple[float, ...]:
    """
    Преобразует строку вида "0,0.33,0.66,1" в кортеж квантилей.

    Args:
        qs (str): Квантили в диапазоне [0, 1], через запятую.

    Returns:
        Tuple[float, ...]: Кортеж квантилей.

    Raises:
        ValueError: Если квантили вне [0,1], меньше двух или не строго возрастают.
    """
    parts = tuple(float(x.strip()) for x in qs.split(","))
    if any(not (0.0 <= q <= 1.0) for q in parts):
        raise ValueError("Квантили должны быть в диапазоне [0, 1].")
    if len(parts) < 2:
        raise ValueError("Нужно минимум 2 квантили.")
    if not np.all(np.diff(parts) > 0):
        raise ValueError("Квантили должны строго возрастать.")
    return parts


def _validate_column_numeric(df: pd.DataFrame, column: str) -> None:
    """
    Проверяет наличие и числовой тип столбца.

    Args:
        df (pd.DataFrame): Таблица данных.
        column (str): Имя столбца.

    Raises:
        KeyError: Если столбца нет в df.
        TypeError: Если столбец не числового типа.
    """
    if column not in df.columns:
        raise KeyError(f"Столбец '{column}' не найден. Доступные: {list(df.columns)}")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise TypeError(
            f"Столбец '{column}' должен быть числовым, " f"dtype={df[column].dtype!s}."
        )


def _safe_read_table(path: Path) -> pd.DataFrame:
    """
    Читает табличные данные, определяя формат по расширению.

    Args:
        path (Path): Путь к файлу (csv/json).

    Returns:
        pd.DataFrame: Загруженная таблица.

    Raises:
        FileNotFoundError: Если файл не существует или не является файлом.
        ValueError: Если формат не поддерживается.
    """
    if not path.exists():
        raise FileNotFoundError(f"Файл '{path}' не найден.")
    if not path.is_file():
        raise FileNotFoundError(f"'{path}' не является файлом.")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"Неподдерживаемый формат '{ext}'. "
            f"Используйте csv/json."
        )

    if ext == ".csv":
        return pd.read_csv(path)
    return pd.read_json(path)


def _strictly_increasing(values: List[float], eps: float = 1e-12) -> List[float]:
    """
    Гарантирует строгую монотонность последовательности (фиксит равные квантили).

    Args:
        values (List[float]): Исходные значения.
        eps (float): Минимальная прибавка для выравнивания.

    Returns:
        List[float]: Строго возрастающая последовательность.
    """
    out = values[:]
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + eps
    return out


def build_bins(
    df: pd.DataFrame,
    column: str,
    *,
    fixed_edges: Optional[Iterable[float]] = None,
    quantiles: Optional[Iterable[float]] = None,
    labels: Optional[Iterable[str]] = None,
) -> BinSpec:
    """
    Формирует BinSpec на основе фиксированных границ или квантилей.

    Args:
        df (pd.DataFrame): Таблица данных.
        column (str): Числовой столбец для биннинга.
        fixed_edges (Iterable[float] | None): Явные границы, строго возрастающие.
        quantiles (Iterable[float] | None): Квантили в [0,1], строго возрастающие.
        labels (Iterable[str] | None): Метки категорий; если None — сгенерируются
                                       автоматически.

    Returns:
        BinSpec: Структура с границами и метками.

    Raises:
        ValueError: Если одновременно заданы fixed_edges и quantiles, либо не
                    задано ничего.
        ValueError: Если размеры/монотонность границ нарушены, или labels не
                    согласованы.
        KeyError/TypeError: Если столбец отсутствует или не числовой.
    """
    _validate_column_numeric(df, column)

    if fixed_edges is not None and quantiles is not None:
        raise ValueError("Укажите только один вариант: fixed_edges ИЛИ quantiles.")
    if fixed_edges is None and quantiles is None:
        raise ValueError("Нужно задать fixed_edges или quantiles.")

    if fixed_edges is not None:
        edges = tuple(float(x) for x in fixed_edges)
        if len(edges) < 2 or not np.all(np.diff(edges) > 0):
            raise ValueError("fixed_edges должны строго возрастать и иметь длину >= 2.")
    else:
        qs = tuple(float(q) for q in quantiles)  # type: ignore[arg-type]
        if (
            len(qs) < 2
            or not np.all(np.diff(qs) > 0)
            or any(q < 0 or q > 1 for q in qs)
        ):
            raise ValueError(
                "quantiles должны быть в [0,1], строго возрастать и иметь "
                "длину >= 2."
            )
        vals = df[column].quantile(qs, interpolation="linear")
        edges = tuple(_strictly_increasing(vals.to_numpy().tolist()))

    n_intervals = len(edges) - 1
    if labels is None:
        lbls = tuple(f"bin_{i}" for i in range(n_intervals))
    else:
        lbls = tuple(str(s) for s in labels)
        if len(lbls) != n_intervals:
            raise ValueError(
                f"Число labels должно быть {n_intervals}, " f"получено {len(lbls)}."
            )

    return BinSpec(edges=edges, labels=lbls)


def make_category(
    df: pd.DataFrame,
    column: str,
    binspec: BinSpec,
    *,
    method: str = "cut",
    inclusive: str = "right",
    out_col: Optional[str] = None,
) -> pd.Series:
    """
    Создаёт категориальный столбец по числовому признаку.

    Args:
        df (pd.DataFrame): Таблица данных.
        column (str): Имя числового столбца.
        binspec (BinSpec): Границы и метки.
        method (str): 'cut' — через pandas.cut; 'select' — через np.select.
        inclusive (str): Тип включения границ для pandas.cut (совместимо через
                         right/include_lowest).
        out_col (str | None): Имя выходного столбца; если None — только вернуть
                              Series.

    Returns:
        pd.Series: Категориальная серия (ordered).

    Raises:
        ValueError: Если method не 'cut' и не 'select'.
        KeyError/TypeError: Если столбец отсутствует или не числовой.
    """
    _validate_column_numeric(df, column)
    method = method.lower().strip()
    if method not in {"cut", "select"}:
        raise ValueError("method должен быть 'cut' или 'select'.")

    edges, labels = binspec.edges, binspec.labels

    if method == "cut":
        cat = pd.cut(
            df[column].to_numpy(copy=False),
            bins=np.asarray(edges, dtype=float),
            labels=list(labels),
            include_lowest=True,
            right=(inclusive in {"right", "neither"}),
        )
        cat = pd.Categorical(cat, categories=list(labels), ordered=True)
    else:
        masks = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            if i == 0:
                m = (df[column] >= lo) & (df[column] <= hi)
            else:
                m = (df[column] > lo) & (df[column] <= hi)
            masks.append(m)
        cat = pd.Categorical(
            np.select(masks, labels, default=np.nan),
            categories=list(labels),
            ordered=True,
        )

    if out_col:
        df[out_col] = cat
    return cat


def category_distribution(cat: pd.Series) -> pd.Series:
    """
    Вычисляет доли по категориям (без учёта NaN).

    Args:
        cat (pd.Series): Категориальная серия.

    Returns:
        pd.Series: Доли категорий, индекс — метки, значения — доли в [0,1].
    """
    from pandas.api.types import CategoricalDtype

    if not isinstance(cat.dtype, CategoricalDtype):
        cat = cat.astype("category")

    counts = pd.Series(cat, dtype="category").value_counts(dropna=False)
    return counts.loc[counts.index.notna()].pipe(lambda s: s / s.sum())


def plot_bar_distribution(
    cat: pd.Series,
    title: str = "",
    save_to: Optional[Path] = None,
    hide_axes: bool = False,
) -> None:
    """
    Строит bar plot распределения категорий.

    Args:
        cat (pd.Series): Категориальная серия.
        title (str): Заголовок графика.
        save_to (Path | None): Путь сохранения. Если None — только показать
                               (если есть DISPLAY).
        hide_axes (bool): Если True — отключить отображение осей
                          (ax.set_axis_off()).

    Returns:
        None
    """
    dist = category_distribution(cat)

    ax = dist.plot(kind="bar")
    ax.set_title(title or "Category distribution")
    ax.set_xlabel("Категория")
    ax.set_ylabel("Доля")

    if hide_axes:
        ax.set_axis_off()

    plt.tight_layout()

    if save_to:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_to, dpi=150, bbox_inches="tight")

    if os.environ.get("DISPLAY"):
        plt.show()

    plt.close()


def load_data(source: str, input_path: Optional[Path]) -> pd.DataFrame:
    """
    Загружает данные из sklearn diabetes или из локального файла.

    Args:
        source (str): 'sklearn_diabetes' или 'file'.
        input_path (Path | None): Путь к файлу (если source='file').

    Returns:
        pd.DataFrame: Таблица данных.

    Raises:
        ValueError: Если source неизвестен или input_path не задан при 'file'.
        RuntimeError: Если scikit-learn не установлен при 'sklearn_diabetes'.
    """
    source = source.lower().strip()

    if source == "sklearn_diabetes":
        try:
            from sklearn.datasets import load_diabetes
        except Exception as e:
            raise RuntimeError(
                "Не удалось импортировать scikit-learn. Установите пакет."
            ) from e
        data = load_diabetes(as_frame=True)
        return data.frame

    if source == "file":
        if input_path is None:
            raise ValueError("Для source='file' требуется указать --input-path.")
        return _safe_read_table(input_path)

    raise ValueError("source должен быть 'sklearn_diabetes' или 'file'.")


def build_argparser() -> argparse.ArgumentParser:
    """
    Создаёт парсер аргументов командной строки.

    Returns:
        argparse.ArgumentParser: Инициализированный парсер.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Создание категориального признака по диапазонам числового столбца "
            "и bar-plot."
        )
    )
    parser.add_argument(
        "--source",
        choices=["sklearn_diabetes", "file"],
        default=DEFAULT_SOURCE,
        help="Источник данных.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Путь к файлу (csv/json) при --source file.",
    )
    parser.add_argument(
        "--column",
        default=DEFAULT_COLUMN,
        help=(f"Числовой столбец для биннинга (по умолчанию '{DEFAULT_COLUMN}')."),
    )
    parser.add_argument(
        "--method",
        choices=["cut", "select"],
        default=DEFAULT_METHOD,
        help="Метод: 'cut' или 'select'.",
    )
    parser.add_argument(
        "--fixed-edges",
        type=str,
        default=None,
        help="Явные границы, напр.: '-inf,30,70,inf'.",
    )
    parser.add_argument(
        "--quantiles",
        type=str,
        default=None,
        help="Квантили, напр.: '0,0.33,0.66,1'.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Метки категорий, напр.: 'низкий,средний,высокий'.",
    )
    parser.add_argument(
        "--out-col",
        type=str,
        default=None,
        help="Имя выходного столбца (по умолчанию '<column>_category').",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=None,
        help="Куда сохранить результирующий CSV.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Куда сохранить bar-plot (png/pdf/svg...).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=DEFAULT_TITLE,
        help="Заголовок графика.",
    )
    parser.add_argument(
        "--hide-axes",
        action="store_true",
        help="Отключить отображение осей на графике (если не нужны).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """
    Точка входа CLI.

    Args:
        argv (List[str] | None): Аргументы командной строки (для тестов можно
                                 передать список).

    Returns:
        None
    """
    args = build_argparser().parse_args(argv)

    df = load_data(args.source, args.input_path)

    column = args.column
    _validate_column_numeric(df, column)

    if args.labels is None:
        labels = None
    else:
        labels = tuple(s.strip() for s in args.labels.split(","))

    if args.fixed_edges is not None:
        edges = _parse_edges_fixed(args.fixed_edges)
        binspec = build_bins(df, column, fixed_edges=edges, labels=labels)
    elif args.quantiles is not None:
        qs = _parse_quantiles(args.quantiles)
        binspec = build_bins(df, column, quantiles=qs, labels=labels)
    else:
        binspec = build_bins(
            df,
            column,
            fixed_edges=(-np.inf, 0.03, 0.07, np.inf),
            labels=("низкий", "средний", "высокий"),
        )

    out_col = args.out_col or f"{column}_category"
    cat = make_category(
        df,
        column,
        binspec,
        method=args.method,
        inclusive="right",
        out_col=out_col,
    )

    dist = category_distribution(cat)
    print("Доли по категориям:")
    print(dist.to_string())

    plot_bar_distribution(
        cat,
        title=args.title,
        save_to=args.save_plot,
        hide_axes=args.hide_axes,
    )

    if args.save_csv is not None:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.save_csv, index=False)
        print(f"Сохранено: {args.save_csv}")


if __name__ == "__main__":
    main()
