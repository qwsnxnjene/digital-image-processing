"""
Сглаживание (осреднение) изображения по пространству.

Окрестность пикселя a радиуса r - квадрат B(a, r) = {z : max(|z1 - a1|, |z2 - a2|) <= r}.
В нём (2r + 1) x (2r + 1) пикселей, при r = 1 - 9 пикселей. Новая яркость пикселя -
среднее арифметическое яркостей пикселей его окрестности:
    x_a = (1 / |B(a, r)|) * sum(x_z, z из B(a, r)).
У границ изображения окрестность обрезается (становится прямоугольной), и среднее
считается только по тем пикселям, которые есть на изображении, то есть |B(a, r)| там
меньше. Цветное изображение сглаживается по каждой компоненте R, G, B отдельно.
Результат заменяет изображение в окне; операция отменяется (Ctrl+Z).

Файл расширяет приложение из task5.py: положите его рядом с task1.py, task3.py, task4.py,
task5.py. Запуск:  python task7.py
"""

from tkinter import messagebox, simpledialog

import numpy as np

from task1 import arrays_to_image, image_to_arrays
from task3 import _submenu
from task5 import NoiseApp

MAX_RADIUS = 1000       # наибольший радиус окрестности


def window_sum(a, radius, axis):
    """Сумма элементов в окне [i - r, i + r] вдоль оси axis для каждого i.

    У краёв окно обрезается. Возвращает суммы и число элементов в окне для каждого i.
    Суммы берутся через накопленные суммы: сумма окна = c[конец] - c[начало].
    """
    n = a.shape[axis]
    c = np.cumsum(a, axis=axis, dtype=np.int64)
    c = np.insert(c, 0, 0, axis=axis)                  # c[k] = сумма первых k элементов
    i = np.arange(n)
    start = np.maximum(i - radius, 0)                  # окно обрезано по краям
    stop = np.minimum(i + radius, n - 1) + 1
    return np.take(c, stop, axis=axis) - np.take(c, start, axis=axis), stop - start


def smooth_channel(a, radius):
    """Осреднение одного канала (массив h x w) по квадратной окрестности радиуса radius."""
    s, rows = window_sum(a, radius, axis=0)            # сумма по строкам окна
    s, cols = window_sum(s, radius, axis=1)            # затем по столбцам: сумма по всему окну
    count = rows[:, None] * cols[None, :]              # |B(a, r)| для каждого пикселя
    return ((2 * s + count) // (2 * count)).astype(np.uint8)   # среднее, округлённое до целого


def smooth_image(img, radius):
    """Возвращает новое изображение, сглаженное по пространству (радиус окрестности radius)."""
    r, g, b = image_to_arrays(img)
    return arrays_to_image(smooth_channel(r, radius),
                           smooth_channel(g, radius),
                           smooth_channel(b, radius))


class SmoothingApp(NoiseApp):
    """Приложение из task5.py + сглаживание изображения по пространству."""

    def __init__(self):
        super().__init__()
        menubar = self.nametowidget(self.cget("menu"))
        image_menu = _submenu(menubar, "Изображение")
        image_menu.add_separator()
        image_menu.add_command(label="Сглаживание (осреднение по окрестности)...",
                               accelerator="Ctrl+M", command=self.smooth)
        self.bind("<Control-m>", lambda e: self.smooth())

    def smooth(self):
        """Заменить изображение сглаженным по пространству."""
        if self.image is None:
            messagebox.showinfo("Сглаживание", "Сначала откройте изображение.")
            return
        radius = simpledialog.askinteger(
            "Сглаживание",
            "Радиус окрестности r.\n"
            "Введите r:",
            parent=self, initialvalue=1, minvalue=1, maxvalue=MAX_RADIUS)
        if radius is None:                             # диалог закрыт
            return
        new = smooth_image(self.image, radius)
        self.push_undo(f"сглаживание (r = {radius})")
        x, y = self.canvas.xview()[0], self.canvas.yview()[0]
        self._display(new)                             # размер изображения прежний
        self.canvas.xview_moveto(x)                    # прокрутка не сбрасывается
        self.canvas.yview_moveto(y)
        self._update_status()


if __name__ == "__main__":
    SmoothingApp().mainloop()