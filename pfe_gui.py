# -*- coding: utf-8 -*-
"""ПФЭ 2^3: регрессионный анализ + 2D/3D визуализация (Tkinter GUI).

Запуск:   python pfe_gui.py
Сборка exe (Windows):
    pyinstaller --onefile --windowed --name PFE_Analysis pfe_gui.py
"""
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import numpy as np

# --- matplotlib: выбираем интерактивный бэкенд, совместимый с Tk ---
import matplotlib
try:
    matplotlib.use('TkAgg')
except ImportError:
    pass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm


# ---------- Значения по умолчанию ----------
DEFAULT_Y = "95, 80, 84, 47, 81, 49, 51, 5"
DEFAULT_Y2 = "80, 82, 79"
DEFAULT_X = """1,  1,  1
-1,  1,  1
1, -1,  1
-1, -1,  1
1,  1, -1
-1,  1, -1
1, -1, -1
-1, -1, -1"""

FACES = [('x1',  1, 1, 2, 'Передняя x1=+1'),
         ('x2',  1, 0, 2, 'Правая x2=+1'),
         ('x1', -1, 1, 2, 'Задняя x1=-1'),
         ('x2', -1, 0, 2, 'Левая x2=-1'),
         ('x3', -1, 0, 1, 'Нижняя x3=-1'),
         ('x3',  1, 0, 1, 'Верхняя x3=+1')]


# ---------- Парсеры ----------
def parse_vector(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.replace(',', ' ').split()], dtype=float)


def parse_matrix(s: str) -> np.ndarray:
    rows = []
    for line in s.strip().splitlines():
        line = line.strip()
        if line:
            rows.append([float(x) for x in line.replace(',', ' ').split()])
    return np.array(rows, dtype=float)


# ---------- Математика ----------
def analyze(X, Y, Y2_rep, t_val, F_table):
    N = len(Y)
    F = np.column_stack([np.ones(N), X,
                         X[:, 0] * X[:, 1],
                         X[:, 0] * X[:, 2],
                         X[:, 1] * X[:, 2]])
    b = F.T @ Y / N
    Y_calc = F @ b
    dY = Y_calc - Y

    Y2_mean = Y2_rep.mean()
    S_y2 = np.sum((Y2_rep - Y2_mean) ** 2) / (len(Y2_rep) - 1)
    S_y = np.sqrt(S_y2)
    S_bi = S_y / 6
    db = t_val * S_bi

    m_signif = 6
    S_ad2 = np.sum(dY ** 2) / (N - (m_signif + 1))
    F_calc = S_ad2 / S_y2

    return dict(
        Y_exp=Y, b=b, Y_calc=Y_calc, dY=dY,
        Y2_mean=Y2_mean, S_y2=S_y2, S_y=S_y, S_bi=S_bi, db=db,
        S_ad2=S_ad2, F_calc=F_calc, adequate=(F_calc <= F_table),
    )


def line_on_face(b, face, fixed_value, var1, var2, target):
    face_idx = {'x1': 0, 'x2': 1, 'x3': 2}[face]

    def Y_of(x1, x2, x3):
        return (b[0] + b[1]*x1 + b[2]*x2 + b[3]*x3
                + b[4]*x1*x2 + b[5]*x1*x3 + b[6]*x2*x3)

    pts = []
    for xv in np.linspace(-1, 1, 200):
        base = np.zeros(3)
        base[face_idx] = fixed_value
        base[var1] = xv
        A = Y_of(*base)
        base[var2] = 1.0
        B = Y_of(*base) - A
        if abs(B) > 1e-9:
            v2 = (target - A) / B
            if -1.0 <= v2 <= 1.0:
                pts.append((xv, v2))
    return np.array(pts)


# ---------- Графики ----------
def plot_2d(b, target):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (face, val, v1, v2, title) in zip(axes.ravel(), FACES):
        pts = line_on_face(b, face, val, v1, v2, target)
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], 'b-o', ms=3)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.grid(True)
        ax.set_xlabel(['x1', 'x2', 'x3'][v1])
        ax.set_ylabel(['x1', 'x2', 'x3'][v2])
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_3d(X, Y, b, target):
    fig = plt.figure(figsize=(14, 7))

    # --- Панель A: куб + точки плана + линии уровня ---
    axA = fig.add_subplot(1, 2, 1, projection='3d')

    corners = np.array([[sx, sy, sz]
                        for sx in (-1, 1)
                        for sy in (-1, 1)
                        for sz in (-1, 1)])
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            if np.sum(np.abs(corners[i] - corners[j])) == 2:
                p, q = corners[i], corners[j]
                axA.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]],
                         color='gray', lw=0.8, alpha=0.5)

    sc = axA.scatter(X[:, 0], X[:, 1], X[:, 2], c=Y, cmap='viridis',
                     s=110, edgecolor='k', depthshade=False, zorder=10)
    for (x1v, x2v, x3v), yv in zip(X, Y):
        axA.text(x1v + 0.05, x2v + 0.05, x3v + 0.05, f"{yv:.0f}",
                 fontsize=8, color='black')

    first = True
    for face, val, v1, v2, _ in FACES:
        pts = line_on_face(b, face, val, v1, v2, target)
        if len(pts) == 0:
            continue
        face_idx = {'x1': 0, 'x2': 1, 'x3': 2}[face]
        P = np.zeros((len(pts), 3))
        P[:, face_idx] = val
        P[:, v1] = pts[:, 0]
        P[:, v2] = pts[:, 1]
        axA.plot(P[:, 0], P[:, 1], P[:, 2], 'r-', lw=2.2,
                 label=f'Y = {target}' if first else None)
        first = False

    axA.set_xlabel('x1'); axA.set_ylabel('x2'); axA.set_zlabel('x3')
    axA.set_xlim(-1, 1); axA.set_ylim(-1, 1); axA.set_zlim(-1, 1)
    axA.set_title('План ПФЭ 2³ + линия уровня')
    axA.view_init(elev=22, azim=35)
    axA.legend(loc='upper left')
    fig.colorbar(sc, ax=axA, shrink=0.7, pad=0.1, label='Yэксп')

    # --- Панель B: изоповерхность Y=target как семейство сечений x3=const ---
    axB = fig.add_subplot(1, 2, 2, projection='3d')
    x1_vals = np.linspace(-1, 1, 300)
    x3_slices = np.linspace(-1, 1, 41)
    for x3v in x3_slices:
        A = b[1] + b[5] * x3v
        B = b[2] + b[6] * x3v
        C = b[4]
        D = (target - b[0]) - b[3] * x3v
        denom = B + C * x1_vals
        with np.errstate(divide='ignore', invalid='ignore'):
            x2_vals = (D - A * x1_vals) / denom
        mask = np.isfinite(x2_vals) & (np.abs(x2_vals) <= 1.0)
        if mask.any():
            color = cm.coolwarm((x3v + 1) / 2)
            axB.plot(x1_vals[mask], x2_vals[mask],
                     np.full(mask.sum(), x3v),
                     color=color, lw=1.1, alpha=0.75)

    axB.set_xlabel('x1'); axB.set_ylabel('x2'); axB.set_zlabel('x3')
    axB.set_xlim(-1, 1); axB.set_ylim(-1, 1); axB.set_zlim(-1, 1)
    axB.set_title(f'Изоповерхность Y = {target}')
    axB.view_init(elev=22, azim=35)
    return fig


# ---------- GUI ----------
class PfeApp:
    def __init__(self, root):
        self.root = root
        root.title("ПФЭ 2³ — регрессионный анализ")
        root.geometry("760x780")

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill='both', expand=True)

        ttk.Label(frm, text="Y (8 значений через пробел или запятую):").pack(anchor='w')
        self.e_y = ttk.Entry(frm, width=90)
        self.e_y.insert(0, DEFAULT_Y)
        self.e_y.pack(fill='x', pady=(0, 8))

        ttk.Label(frm, text="Y параллельных опытов (в точке 2):").pack(anchor='w')
        self.e_y2 = ttk.Entry(frm, width=90)
        self.e_y2.insert(0, DEFAULT_Y2)
        self.e_y2.pack(fill='x', pady=(0, 8))

        ttk.Label(frm, text="Матрица X (8 строк по 3 числа):").pack(anchor='w')
        self.t_x = scrolledtext.ScrolledText(frm, height=10, width=90)
        self.t_x.insert('1.0', DEFAULT_X)
        self.t_x.pack(fill='x', pady=(0, 8))

        p = ttk.Frame(frm)
        p.pack(fill='x', pady=(0, 8))
        ttk.Label(p, text="Уровень линии Y:").grid(row=0, column=0, sticky='w')
        self.e_target = ttk.Entry(p, width=10); self.e_target.insert(0, "61.5")
        self.e_target.grid(row=0, column=1, sticky='w', padx=(5, 15))
        ttk.Label(p, text="t (Стьюдент):").grid(row=0, column=2, sticky='w')
        self.e_t = ttk.Entry(p, width=10); self.e_t.insert(0, "4.3")
        self.e_t.grid(row=0, column=3, sticky='w', padx=(5, 15))
        ttk.Label(p, text="F табл.:").grid(row=0, column=4, sticky='w')
        self.e_F = ttk.Entry(p, width=10); self.e_F.insert(0, "19.30")
        self.e_F.grid(row=0, column=5, sticky='w', padx=(5, 15))

        bf = ttk.Frame(frm)
        bf.pack(fill='x', pady=(0, 8))
        ttk.Button(bf, text="Рассчитать + 2D", command=self.run_2d).pack(side='left', padx=(0, 8))
        ttk.Button(bf, text="Рассчитать + 3D", command=self.run_3d).pack(side='left', padx=(0, 8))
        ttk.Button(bf, text="Всё сразу (2D + 3D)", command=self.run_all).pack(side='left')

        ttk.Label(frm, text="Результаты:").pack(anchor='w')
        self.t_out = scrolledtext.ScrolledText(frm, height=16, width=90)
        self.t_out.pack(fill='both', expand=True)

    # --- helpers ---
    def _inputs(self):
        try:
            Y = parse_vector(self.e_y.get())
            Y2 = parse_vector(self.e_y2.get())
            X = parse_matrix(self.t_x.get('1.0', 'end-1c'))
            target = float(self.e_target.get())
            t_val = float(self.e_t.get())
            F_table = float(self.e_F.get())
        except Exception as e:
            messagebox.showerror("Ошибка ввода", str(e)); return None
        if len(Y) != len(X):
            messagebox.showerror("Ошибка", "Число Y ≠ числу строк X"); return None
        if X.ndim != 2 or X.shape[1] != 3:
            messagebox.showerror("Ошибка", "Матрица X должна быть (N × 3)"); return None
        return X, Y, Y2, target, t_val, F_table

    def _show(self, r, t_val, F_table):
        names = ['b0', 'b1', 'b2', 'b3', 'b12', 'b13', 'b23']
        b = r['b']
        lines = ["Коэффициенты регрессии:"]
        for n, v in zip(names, b):
            lines.append(f"  {n:>3} = {v:8.3f}")
        lines += [
            "",
            f"Yэксп: {np.array2string(r['Y_exp'], precision=2)}",
            f"Yрасч: {np.array2string(r['Y_calc'], precision=2)}",
            f"ΔY   : {np.array2string(r['dY'], precision=2)}",
            f"Σ(ΔY)² = {np.sum(r['dY']**2):.2f}",
            "",
            f"Y2_mean = {r['Y2_mean']:.2f}",
            f"S_y² = {r['S_y2']:.2f}, S_y = {r['S_y']:.2f}, S_bi = {r['S_bi']:.2f}",
            f"Δb = ±{r['db']:.2f}",
            f"Значимы: {[bool(abs(v) > r['db']) for v in b]}",
            "",
            f"S_ad² = {r['S_ad2']:.2f}, F_расч = {r['F_calc']:.2f}",
            f"F_табл = {F_table:.2f}",
            "Модель адекватна" if r['adequate'] else "Модель неадекватна",
        ]
        self.t_out.delete('1.0', 'end')
        self.t_out.insert('1.0', "\n".join(lines))

    # --- действия ---
    def _prep(self):
        data = self._inputs()
        if not data:
            return None
        X, Y, Y2, target, t_val, F_table = data
        r = analyze(X, Y, Y2, t_val, F_table)
        self._show(r, t_val, F_table)
        return X, Y, r, target

    def run_2d(self):
        d = self._prep()
        if not d: return
        X, Y, r, target = d
        plt.close('all')
        plot_2d(r['b'], target)
        plt.show()

    def run_3d(self):
        d = self._prep()
        if not d: return
        X, Y, r, target = d
        plt.close('all')
        plot_3d(X, Y, r['b'], target)
        plt.show()

    def run_all(self):
        d = self._prep()
        if not d: return
        X, Y, r, target = d
        plt.close('all')
        plot_2d(r['b'], target)
        plot_3d(X, Y, r['b'], target)
        plt.show()


def main():
    root = tk.Tk()
    PfeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()