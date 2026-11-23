import tkinter as tk
from tkinter import messagebox

import numpy as np

from task1 import arrays_to_image
from task3 import _submenu
from task4 import SegmentationApp

BASE_LEVEL = 128
MAX_SIDE = 5000
MAX_SIGMA = 128


def gaussian_noise_image(h, w, sigma, seed=None):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((h, w), dtype=np.float32)
    noise = sigma * z
    y = np.clip(np.rint(BASE_LEVEL + noise), 0, 255).astype(np.uint8)
    return arrays_to_image(y, y, y)


class NoiseDialog(tk.Toplevel):
    def __init__(self, parent, h, w):
        super().__init__(parent)
        self.title("Гауссовский шум")
        self.transient(parent)
        self.resizable(False, False)
        self.result = None

        self.v_h = tk.StringVar(value=str(h))
        self.v_w = tk.StringVar(value=str(w))
        self.v_sigma = tk.StringVar(value="20")

        body = tk.Frame(self, padx=14, pady=12)
        body.pack()
        fields = (("Высота h, пикс.:", self.v_h),
                  ("Ширина w, пикс.:", self.v_w),
                  ("СКО \u03c3:", self.v_sigma))
        for row, (text, var) in enumerate(fields):
            tk.Label(body, text=text, anchor="w").grid(row=row, column=0, sticky="w", pady=2)
            entry = tk.Entry(body, textvariable=var, width=12)
            entry.grid(row=row, column=1, padx=(8, 0), pady=2)
            if row == 0:
                entry.focus_set()
                entry.select_range(0, "end")

        buttons = tk.Frame(body)
        buttons.grid(row=3, column=0, columnspan=2, pady=(12, 0))
        tk.Button(buttons, text="Создать", width=10, command=self._ok).pack(side="left", padx=4)
        tk.Button(buttons, text="Отмена", width=10, command=self.destroy).pack(side="left", padx=4)

        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()

    def _ok(self):
        try:
            h, w = int(self.v_h.get()), int(self.v_w.get())
            sigma = float(self.v_sigma.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("Ошибка", "h и w должны быть целыми числами, СКО - числом.",
                                 parent=self)
            return
        if not (1 <= h <= MAX_SIDE and 1 <= w <= MAX_SIDE):
            messagebox.showerror("Ошибка", f"Размеры h и w - от 1 до {MAX_SIDE}.", parent=self)
            return
        if not 0 <= sigma <= MAX_SIGMA:
            messagebox.showerror("Ошибка", f"СКО - число от 0 до {MAX_SIGMA}.", parent=self)
            return
        self.result = (h, w, sigma)
        self.destroy()


class NoiseApp(SegmentationApp):
    def __init__(self):
        super().__init__()
        menubar = self.nametowidget(self.cget("menu"))
        noise_menu = _submenu(menubar, "Шум")
        noise_menu.add_command(label="Смоделировать гауссовский шум...", accelerator="Ctrl+N",
                               command=self.make_noise)
        self.bind("<Control-n>", lambda e: self.make_noise())

    def _ask_noise_params(self, h, w):
        dialog = NoiseDialog(self, h, w)
        self.wait_window(dialog)
        return dialog.result

    def make_noise(self):
        h, w = (self.image.height, self.image.width) if self.image is not None else (256, 256)
        params = self._ask_noise_params(h, w)
        if params is None:
            return
        h, w, sigma = params
        new = gaussian_noise_image(h, w, sigma)
        self.push_undo("моделирование шума")
        self.path = f"шум {w}x{h} СКО {sigma:g}".replace(".", ",")
        self.set_image(new)


if __name__ == "__main__":
    NoiseApp().mainloop()