"""
Face Similarity Comparison App
InsightFace ベースの顔認識・類似度比較ツール
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
from collections import deque

try:
    from insightface.app import FaceAnalysis
except ImportError:
    raise ImportError("insightface が見つかりません。README の手順でインストールしてください。")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}

HISTORY_LEN = 10          # 直近 N フレームで平均化


class FaceComparisonApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face Similarity Comparison")
        self.root.geometry("1280x800")
        self.root.minsize(900, 600)

        self.status_var = tk.StringVar(value="InsightFace を初期化中…")
        self._setup_ui()
        self.root.after(100, self._init_model)

        # ── 状態 ──
        self.reference_embedding: np.ndarray | None = None
        self.files: list[str] = []
        self.current_frame: np.ndarray | None = None
        self.current_faces: list = []
        self.similarity_history: deque[float] = deque(maxlen=HISTORY_LEN)
        self.is_playing = False
        self.cap: cv2.VideoCapture | None = None
        self.is_video = False
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        self._after_id = None

    # ────────────────────────────────
    #  モデル初期化
    # ────────────────────────────────
    def _init_model(self):
        try:
            self.face_app = FaceAnalysis(
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            self.status_var.set("準備完了 — ファイルを追加してください")
        except Exception as e:
            messagebox.showerror("初期化エラー", str(e))
            self.status_var.set(f"エラー: {e}")

    # ────────────────────────────────
    #  UI 構築
    # ────────────────────────────────
    def _setup_ui(self):
        # ── 左パネル (ファイルリスト) ──────────────────
        left = ttk.Frame(self.root, width=210)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 2), pady=6)
        left.pack_propagate(False)

        btn_frame = ttk.Frame(left)
        btn_frame.pack(fill=tk.X)
        ttk.Button(btn_frame, text="ファイル追加", command=self.add_files).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(btn_frame, text="クリア", command=self.clear_files).pack(
            side=tk.LEFT
        )

        self.file_listbox = tk.Listbox(
            left, selectmode=tk.SINGLE, activestyle="dotbox", font=("", 9)
        )
        sb = ttk.Scrollbar(left, command=self.file_listbox.yview)
        self.file_listbox.config(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        self.file_listbox.bind("<<ListboxSelect>>", self._on_file_select)

        # ── 中央パネル (キャンバス＋コントロール) ──────
        center = ttk.Frame(self.root)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=6)

        self.canvas = tk.Canvas(center, bg="#1a1a1a", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Configure>", lambda e: self._redisplay())

        # 再生コントロール
        ctrl = ttk.Frame(center)
        ctrl.pack(fill=tk.X, pady=(2, 0))
        self.play_btn = ttk.Button(ctrl, text="▶ 再生", width=8, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT)
        ttk.Button(ctrl, text="1フレーム→", width=10, command=self.next_frame).pack(
            side=tk.LEFT
        )
        self.frame_var = tk.IntVar()
        self.frame_slider = ttk.Scale(
            ctrl, orient=tk.HORIZONTAL, variable=self.frame_var,
            command=self._on_slider_change
        )
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.frame_label = ttk.Label(ctrl, text="0 / 0", width=12)
        self.frame_label.pack(side=tk.LEFT)

        # ── 右パネル (情報・スコア) ────────────────────
        right = ttk.Frame(self.root, width=220)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 6), pady=6)
        right.pack_propagate(False)

        ttk.Label(right, text="基準顔 (Person 1)", font=("", 10, "bold")).pack(
            pady=(0, 2)
        )
        self.ref_canvas = tk.Canvas(right, width=140, height=140, bg="#333")
        self.ref_canvas.pack()
        self.ref_label = ttk.Label(right, text="クリックで顔を登録", foreground="gray")
        self.ref_label.pack()
        ttk.Button(right, text="登録クリア", command=self.clear_reference).pack(
            fill=tk.X, pady=4
        )

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        ttk.Label(right, text="類似度スコア", font=("", 10, "bold")).pack()
        ttk.Label(right, text=f"(直近 {HISTORY_LEN} フレーム平均)", foreground="gray",
                  font=("", 8)).pack()

        self.score_var = tk.StringVar(value="--")
        ttk.Label(right, textvariable=self.score_var, font=("", 32, "bold"),
                  foreground="#00cc66").pack(pady=4)

        self.score_bar = ttk.Progressbar(right, maximum=100, length=200)
        self.score_bar.pack(fill=tk.X, padx=4)

        self.raw_score_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.raw_score_var, foreground="gray",
                  font=("", 8)).pack()

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        help_text = (
            "【使い方】\n"
            "1. 「ファイル追加」で画像/動画を\n"
            "   複数選択\n"
            "2. リストからファイルを選ぶ\n"
            "3. 緑枠の顔をクリックして\n"
            "   基準顔を登録\n"
            "4. 他のファイルを選んで比較\n"
            "5. 再生 or フレーム送りで\n"
            "   スコアをリアルタイム確認\n\n"
            "※ スコアは cosine 類似度\n"
            "  (0–100%) の10フレーム平均"
        )
        ttk.Label(right, text=help_text, justify=tk.LEFT,
                  font=("", 8), foreground="#888").pack(anchor=tk.W, padx=4)

        # ── ステータスバー ────────────────────────────
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    # ────────────────────────────────
    #  ファイル管理
    # ────────────────────────────────
    def add_files(self):
        paths = filedialog.askopenfilenames(
            title="画像・動画ファイルを選択",
            filetypes=[
                ("メディアファイル",
                 "*.jpg *.jpeg *.png *.bmp *.tiff *.webp "
                 "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("画像", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                ("動画", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("すべて", "*.*"),
            ],
        )
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                self.file_listbox.insert(tk.END, os.path.basename(p))

    def clear_files(self):
        self._stop_playback()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.files.clear()
        self.file_listbox.delete(0, tk.END)
        self.canvas.delete("all")
        self.current_frame = None
        self.current_faces = []

    def _on_file_select(self, _event=None):
        sel = self.file_listbox.curselection()
        if not sel:
            return
        self._load_file(sel[0])

    def _load_file(self, idx: int):
        self._stop_playback()
        self.similarity_history.clear()
        self._update_score_display()

        path = self.files[idx]
        ext = os.path.splitext(path)[1].lower()

        if ext in IMAGE_EXTS:
            self._load_image(path)
        elif ext in VIDEO_EXTS:
            self._load_video(path)
        else:
            messagebox.showwarning("非対応形式", f"対応していない拡張子: {ext}")

    def _load_image(self, path: str):
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("エラー", f"画像を読み込めません:\n{path}")
            return
        self.is_video = False
        self.frame_slider.config(from_=0, to=0)
        self.frame_label.config(text="画像")
        self.current_frame = img
        self._process_and_display(img)
        self.status_var.set(f"画像: {os.path.basename(path)}")

    def _load_video(self, path: str):
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("エラー", f"動画を開けません:\n{path}")
            return
        self.is_video = True
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_slider.config(from_=0, to=max(0, total - 1))
        self._read_and_show_frame()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.status_var.set(
            f"動画: {os.path.basename(path)}  ({total} フレーム, {fps:.1f} fps)"
        )

    # ────────────────────────────────
    #  フレーム処理・表示
    # ────────────────────────────────
    def _process_and_display(self, frame: np.ndarray):
        self.current_frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.face_app.get(rgb)
        self.current_faces = faces

        if self.reference_embedding is not None and faces:
            sims = [self._cosine_sim(self.reference_embedding, f.embedding)
                    for f in faces]
            best = max(sims)
            self.similarity_history.append(best)
            self._update_score_display()

        display = frame.copy()
        for i, face in enumerate(faces):
            b = face.bbox.astype(int)
            cv2.rectangle(display, (b[0], b[1]), (b[2], b[3]), (0, 220, 80), 2)
            cv2.putText(display, f"#{i+1}", (b[0], b[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 80), 2)

        self._last_display_frame = display
        self._redisplay()

    def _redisplay(self):
        if not hasattr(self, "_last_display_frame") or self._last_display_frame is None:
            return
        frame = self._last_display_frame
        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 600
        h, w = frame.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(img)
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._photo)
        self.display_scale = scale
        self.display_offset = (ox, oy)

    def _update_score_display(self):
        if not self.similarity_history:
            self.score_var.set("--")
            self.score_bar["value"] = 0
            self.raw_score_var.set("")
            return
        avg = float(np.mean(self.similarity_history))
        pct = avg * 100
        self.score_var.set(f"{pct:.1f}%")
        self.score_bar["value"] = pct
        latest = self.similarity_history[-1] * 100
        self.raw_score_var.set(
            f"最新: {latest:.1f}%  サンプル数: {len(self.similarity_history)}"
        )

    # ────────────────────────────────
    #  クリックで顔登録
    # ────────────────────────────────
    def _on_canvas_click(self, event):
        if not self.current_faces:
            return
        ox, oy = self.display_offset
        fx = (event.x - ox) / self.display_scale
        fy = (event.y - oy) / self.display_scale

        for i, face in enumerate(self.current_faces):
            b = face.bbox.astype(int)
            if b[0] <= fx <= b[2] and b[1] <= fy <= b[3]:
                self._register_reference(face, i)
                return

    def _register_reference(self, face, idx: int):
        self.reference_embedding = face.embedding.copy()
        self.similarity_history.clear()
        self._update_score_display()
        self.ref_label.config(text=f"顔 #{idx+1} 登録済み", foreground="#00cc66")

        # サムネイル表示
        if self.current_frame is not None:
            b = face.bbox.astype(int)
            h, w = self.current_frame.shape[:2]
            x1, y1 = max(0, b[0]), max(0, b[1])
            x2, y2 = min(w, b[2]), min(h, b[3])
            crop = self.current_frame[y1:y2, x1:x2]
            if crop.size > 0:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb).resize((140, 140))
                self._ref_photo = ImageTk.PhotoImage(pil)
                self.ref_canvas.delete("all")
                self.ref_canvas.create_image(0, 0, anchor=tk.NW, image=self._ref_photo)

        self.status_var.set(f"基準顔を登録しました (顔 #{idx+1})")

    def clear_reference(self):
        self.reference_embedding = None
        self.similarity_history.clear()
        self._update_score_display()
        self.ref_label.config(text="クリックで顔を登録", foreground="gray")
        self.ref_canvas.delete("all")
        self.status_var.set("基準顔をクリアしました")

    # ────────────────────────────────
    #  再生制御
    # ────────────────────────────────
    def toggle_play(self):
        if not self.is_video:
            return
        if self.is_playing:
            self._stop_playback()
        else:
            self.is_playing = True
            self.play_btn.config(text="⏸ 一時停止")
            self._play_loop()

    def _play_loop(self):
        if not self.is_playing or not self.cap:
            return
        ret, frame = self.cap.read()
        if ret:
            pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_var.set(pos)
            self.frame_label.config(text=f"{pos} / {total}")
            self._process_and_display(frame)
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            delay = max(1, int(1000 / fps))
            self._after_id = self.root.after(delay, self._play_loop)
        else:
            self._stop_playback()

    def _stop_playback(self):
        self.is_playing = False
        self.play_btn.config(text="▶ 再生")
        if self._after_id:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def next_frame(self):
        if not self.is_video or not self.cap:
            return
        self._stop_playback()
        self._read_and_show_frame()

    def _read_and_show_frame(self):
        ret, frame = self.cap.read()
        if ret:
            pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_var.set(pos)
            self.frame_label.config(text=f"{pos} / {total}")
            self._process_and_display(frame)

    def _on_slider_change(self, val):
        if not self.is_video or not self.cap or self.is_playing:
            return
        idx = int(float(val))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self.cap.read()
        if ret:
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_label.config(text=f"{idx} / {total}")
            self._process_and_display(frame)

    # ────────────────────────────────
    #  ユーティリティ
    # ────────────────────────────────
    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        val = float(np.dot(a, b) / denom)
        # [-1, 1] → [0, 1]
        return (val + 1.0) / 2.0

    def __del__(self):
        if self.cap:
            self.cap.release()


# ────────────────────────────────────────────────
def main():
    root = tk.Tk()
    app = FaceComparisonApp(root)  # noqa: F841
    root.mainloop()


if __name__ == "__main__":
    main()
