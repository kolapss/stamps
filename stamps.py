import os
import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from reportlab.pdfgen import canvas as pdf_canvas

APP_TITLE = "Факсимиле — удаление фона"
DESCRIPTION = (
    "Загрузите изображение с подписью/печатью. Ползунком подберите порог (threshold),\n"
    "чтобы удалить белый фон. Предпросмотр: слева — оригинал, справа — результат.\n"
    "Сохраните в PNG (с альфа-каналом) или в PDF."
)

# ---- Вспомогательные функции ----

def to_bgra(image_bgr: np.ndarray, threshold: int) -> np.ndarray:
    """Преобразуем BGR->BGRA с альфой по маске «почти белое»."""
    image = np.clip(image_bgr, 0, 255).astype(np.uint8)
    image_bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    # Маска почти белых пикселей по всем каналам >= threshold
    white_mask = cv2.inRange(image, (threshold, threshold, threshold), (255, 255, 255))
    alpha = cv2.bitwise_not(white_mask)
    image_bgra[:, :, 3] = alpha
    return image_bgra


def fit_to_box(img_w: int, img_h: int, box_w: int, box_h: int) -> tuple[int, int]:
    """Сохраняем пропорции, подгоняем под рамку предпросмотра."""
    if img_w == 0 or img_h == 0:
        return 1, 1
    scale = min(box_w / img_w, box_h / img_h)
    return max(1, int(img_w * scale)), max(1, int(img_h * scale))


def np_to_tk(img: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """Преобразуем numpy-изображение (BGR/BGRA) к объекту для Tkinter, с ресайзом."""
    if img.ndim == 3 and img.shape[2] == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
    elif img.ndim == 3 and img.shape[2] == 4:
        img_rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        pil = Image.fromarray(img_rgba)
    else:
        pil = Image.fromarray(img)

    w, h = pil.size
    new_w, new_h = fit_to_box(w, h, max_w, max_h)
    if (new_w, new_h) != (w, h):
        pil = pil.resize((new_w, new_h), Image.LANCZOS)
    return ImageTk.PhotoImage(pil)


# ---- Основное приложение ----

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x720")
        self.minsize(1000, 640)

        self.original_bgr: np.ndarray | None = None
        self.processed_bgra: np.ndarray | None = None
        self.current_path: str | None = None
        self.preview_max_w = 540
        self.preview_max_h = 540

        self._build_ui()

    # ---- UI ----
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Верхняя панель управления
        toolbar = ttk.Frame(self, padding=(12, 10))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(10, weight=1)

        btn_open = ttk.Button(toolbar, text="Открыть изображение…", command=self.on_open)
        btn_open.grid(row=0, column=0, padx=(0, 8))

        ttk.Label(toolbar, text="Threshold:").grid(row=0, column=1)

        self.threshold_var = tk.IntVar(value=229)
        scale = ttk.Scale(toolbar, from_=200, to=255, orient="horizontal", command=self.on_scale)
        scale.set(self.threshold_var.get())
        scale.grid(row=0, column=2, sticky="ew", padx=8)
        toolbar.columnconfigure(2, weight=1)

        self.spin = ttk.Spinbox(toolbar, from_=0, to=255, width=5, textvariable=self.threshold_var,
                                 command=self.on_threshold_changed)
        self.spin.grid(row=0, column=3, padx=(0, 8))
        self.spin.bind("<Return>", lambda e: self.on_threshold_changed())
        self.spin.bind("<FocusOut>", lambda e: self.on_threshold_changed())

        btn_save_png = ttk.Button(toolbar, text="Сохранить PNG", command=self.on_save_png)
        btn_save_png.grid(row=0, column=4, padx=4)

        btn_save_pdf = ttk.Button(toolbar, text="Сохранить PDF", command=self.on_save_pdf)
        btn_save_pdf.grid(row=0, column=5, padx=4)

        # Описание
        desc = tk.Text(self, height=3, wrap="word", borderwidth=0)
        desc.insert("1.0", DESCRIPTION)
        desc.configure(state="disabled")
        desc.grid(row=1, column=0, sticky="ew", padx=12)

        # Область предпросмотра
        preview = ttk.Frame(self, padding=12)
        preview.grid(row=2, column=0, sticky="nsew")
        preview.columnconfigure(0, weight=1)
        preview.columnconfigure(1, weight=1)
        preview.rowconfigure(0, weight=1)

        # Левый — оригинал
        left = ttk.LabelFrame(preview, text="Оригинал")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.left_img_label = ttk.Label(left, anchor="center")
        self.left_img_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Правый — результат
        right = ttk.LabelFrame(preview, text="Результат")
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self.right_img_label = ttk.Label(right, anchor="center")
        self.right_img_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Пустые заглушки предпросмотра
        self._update_previews()

    # ---- Handlers ----
    def on_open(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            messagebox.showerror("Ошибка", "Не удалось открыть файл.")
            return
        # Приводим к BGR, даже если исходник с альфой
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        self.original_bgr = img
        self.current_path = path
        self._process()
        self._update_previews()

    def on_scale(self, _evt=None):
        # Значение с ttk.Scale приходит как строка с плавающей точкой
        try:
            val = int(float(_evt)) if isinstance(_evt, str) else self.threshold_var.get()
        except Exception:
            val = self.threshold_var.get()
        self.threshold_var.set(max(0, min(255, val)))
        self._process()
        self._update_previews()

    def on_threshold_changed(self):
        try:
            val = int(self.threshold_var.get())
        except Exception:
            val = 229
        self.threshold_var.set(max(0, min(255, val)))
        self._process()
        self._update_previews()

    def on_save_png(self):
        if self.processed_bgra is None:
            messagebox.showinfo("Сохранение PNG", "Сначала загрузите изображение.")
            return
        default_name = self._default_name(suffix="_facsimile.png")
        path = filedialog.asksaveasfilename(
            title="Сохранить PNG",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png")],
        )
        if not path:
            return
        # cv2.imwrite не всегда дружит с путями с кириллицей — используем imencode
        success, data = cv2.imencode(".png", self.processed_bgra)
        if not success:
            messagebox.showerror("Ошибка", "Не удалось сохранить PNG.")
            return
        try:
            data.tofile(path)
            messagebox.showinfo("Готово", f"PNG сохранён:\n{path}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить PNG:\n{e}")

    def on_save_pdf(self):
        if self.processed_bgra is None:
            messagebox.showinfo("Сохранение PDF", "Сначала загрузите изображение.")
            return
        default_name = self._default_name(suffix="_facsimile.pdf")
        path = filedialog.asksaveasfilename(
            title="Сохранить PDF",
            defaultextension=".pdf",
            initialfile=default_name,
            filetypes=[("PDF", "*.pdf")],
        )
        if not path:
            return
        try:
            self._save_pdf_impl(path)
            messagebox.showinfo("Готово", f"PDF сохранён:\n{path}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить PDF:\n{e}")

    # ---- Логика обработки ----
    def _process(self):
        if self.original_bgr is None:
            self.processed_bgra = None
            return
        thr = int(self.threshold_var.get())
        self.processed_bgra = to_bgra(self.original_bgr, thr)

    def _update_previews(self):
        # Очищаем превью, если нет изображений
        if self.original_bgr is None:
            self.left_img_label.configure(text="Откройте файл…")
            self.right_img_label.configure(text="Результат появится здесь…")
            self.left_img_label.image = None
            self.right_img_label.image = None
            return

        left_photo = np_to_tk(self.original_bgr, self.preview_max_w, self.preview_max_h)
        self.left_img_label.configure(image=left_photo, text="")
        self.left_img_label.image = left_photo

        if self.processed_bgra is not None:
            right_photo = np_to_tk(self.processed_bgra, self.preview_max_w, self.preview_max_h)
            self.right_img_label.configure(image=right_photo, text="")
            self.right_img_label.image = right_photo
        else:
            self.right_img_label.configure(text="Нет результата")
            self.right_img_label.image = None

    def _default_name(self, suffix: str) -> str:
        if self.current_path:
            base = os.path.splitext(os.path.basename(self.current_path))[0]
            return f"{base}{suffix}"
        return f"output{suffix}"

    def _save_pdf_impl(self, pdf_path: str):
        # Для PDF используем DPI=72 (1 px == 1 pt)
        # Сохраняем временный PNG (в памяти cv2->PIL, затем временный файл)
        bgra = self.processed_bgra
        if bgra is None:
            raise RuntimeError("Нет обработанного изображения")

        # Конвертируем BGRA в RGBA для PIL
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        pil_img = Image.fromarray(rgba)
        width_px, height_px = pil_img.size
        width_pt, height_pt = float(width_px), float(height_px)

        # Временный путь рядом с pdf
        tmp_png = os.path.splitext(pdf_path)[0] + ".__tmp__.png"
        pil_img.save(tmp_png, "PNG")

        try:
            c = pdf_canvas.Canvas(pdf_path, pagesize=(width_pt, height_pt))
            # mask='auto' — прозрачность из PNG
            c.drawImage(tmp_png, 0, 0, width=width_pt, height=height_pt, mask='auto')
            c.save()
        finally:
            try:
                os.remove(tmp_png)
            except OSError:
                pass


if __name__ == "__main__":
    app = App()
    app.mainloop()
