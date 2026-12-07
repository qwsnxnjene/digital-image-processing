"""
Контрастирование зоны интереса: линейное растяжение яркостей.

Для зоны находятся минимальная m и максимальная M амплитуды, затем каждая амплитуда x
зоны заменяется на
    y = (x - m) * 255 / (M - m),
так что самая тёмная яркость зоны становится 0, а самая светлая - 255, а остальные
распределяются между ними пропорционально.
Цветное изображение обрабатывается по каждой компоненте R, G, B отдельно (у каждой
свои m и M). Если все пиксели компоненты в зоне одинаковы (M = m), растягивать нечего,
и она не меняется. Вне зоны изображение не меняется. Операция отменяется (Ctrl+Z).

Файл расширяет приложение из task7.py: положите его рядом с task1.py, task3.py, task4.py,
task5.py, task7.py. Запуск:  python task8.py
"""

from tkinter import messagebox

import numpy as np

from task1 import arrays_to_image, image_to_arrays
from task3 import _submenu
from task7 import SmoothingApp


def stretch_channel(a, roi):
    """Линейное растяжение одного канала a (массив h x w) внутри зоны roi."""
    values = roi.crop(a)[roi.mask]                     # амплитуды пикселей зоны
    m, M = int(values.min()), int(values.max())        # минимум и максимум зоны
    if M == m:                                         # все пиксели одинаковы: растягивать нечего
        return a
    d = M - m
    x = a.astype(np.int64)
    y = (2 * (x - m) * 255 + d) // (2 * d)             # (x - m) * 255 / (M - m), округлённое до целого
    return np.where(roi.full_mask(a.shape), y, a).astype(np.uint8)   # меняем только внутри зоны


def contrast_image(img, roi):
    """Возвращает новое изображение, в котором зона roi контрастирована по каждому каналу."""
    r, g, b = image_to_arrays(img)
    return arrays_to_image(stretch_channel(r, roi),
                           stretch_channel(g, roi),
                           stretch_channel(b, roi))


class ContrastApp(SmoothingApp):
    """Приложение из task7.py + контрастирование зоны интереса."""

    def __init__(self):
        super().__init__()
        menubar = self.nametowidget(self.cget("menu"))
        roi_menu = _submenu(menubar, "Зона интереса")
        roi_menu.add_command(label="Контрастирование зоны (min \u2192 0, max \u2192 255)",
                             accelerator="Ctrl+T", command=self.contrast_zone)
        self.bind("<Control-t>", lambda e: self.contrast_zone())

    def contrast_zone(self):
        """Растянуть яркости зоны интереса на диапазон 0..255."""
        if self.image is None:
            messagebox.showinfo("Контрастирование", "Сначала откройте изображение.")
            return
        if self.roi is None:
            messagebox.showinfo("Контрастирование", "Сначала выделите зону интереса.")
            return
        new = contrast_image(self.image, self.roi)
        if np.array_equal(np.asarray(new), np.asarray(self.image)):
            messagebox.showinfo("Контрастирование",
                                "Яркости зоны уже занимают весь диапазон 0..255 "
                                "или одинаковы: растягивать нечего.")
            return
        self.push_undo("контрастирование зоны")
        x, y = self.canvas.xview()[0], self.canvas.yview()[0]
        self._display(new)                             # зона остаётся на месте
        self.canvas.xview_moveto(x)                    # прокрутка не сбрасывается
        self.canvas.yview_moveto(y)
        self._update_status()


if __name__ == "__main__":
    ContrastApp().mainloop()