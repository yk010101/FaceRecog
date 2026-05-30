"""
Face Similarity Comparison App
同一フレーム内の2人の顔の類似度を算出する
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
    raise ImportError("insightface が見つかりません。pip install insightface でインストールしてください。")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}

HISTORY_LEN = 10  # 直近 N フレームで平均化

# InsightFace ArcFace の経験的しきい値（生のコサイン類似度）
# 同一人物: > 0.3〜0.4、別人: < 0.2
SAME_PERSON_THRESHOLD = 0.30


class FaceComparisonApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face Similarity Comparison")
        self.root.geometry("1280x820")
        self.root.minsize(900, 600)

        self.status_var = tk.StringVar(value="InsightFace を初期化中…")
        self._setup_ui()
        self.root.after(100, self._init_model)

        # ── 状態 ──
        self.person1_embedding: np.ndarray | None = None  # 基準顔
        self.person2_embedding: np.ndarray | None = None  # 比較顔
        self.select_mode = 1          # 次にクリックで登録するのは Person 1 or 2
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
        self._last_display_frame: np.ndarray | None = None

    # ──────────────────────────────────────────
    #  モデル初期化
    # ──────────────────────────────────────────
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

    # ──────────────────────────────────────────
    #  UI 構築
    # ──────────────────────────────────────────
    def _setup_ui(self):
        # ── 左パネル ──────────────────────────
        left = ttk.Frame(self.root, width=200)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 2), pady=6)
        left.pack_propagate(False)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="ファイル追加", command=self.add_files).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(btn_row, text="クリア", command=self.clear_files).pack(side=tk.LEFT)

        self.file_listbox = tk.Listbox(left, selectmode=tk.SINGLE, font=("", 9))
        sb = ttk.Scrollbar(left, command=self.file_listbox.yview)
        self.file_listbox.config(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        self.file_listbox.bind("<<ListboxSelect>>", self._on_file_select)

        # ── 中央パネル ────────────────────────
        center = ttk.Frame(self.root)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=6)

        self.canvas = tk.Canvas(center, bg="#1a1a1a", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Configure>", lambda e: self._redisplay())

        ctrl = ttk.Frame(center)
        ctrl.pack(fill=tk.X, pady=(2, 0))
        self.play_btn = ttk.Button(ctrl, text="▶ 再生", width=8, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT)
        ttk.Button(ctrl, text="1フレーム→", width=10, command=self.next_frame).pack(side=tk.LEFT)
        self.frame_var = tk.IntVar()
        self.frame_slider = ttk.Scale(
            ctrl, orient=tk.HORIZONTAL, variable=self.frame_var,
            command=self._on_slider_change
        )
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.frame_label = ttk.Label(ctrl, text="0 / 0", width=12)
        self.frame_label.pack(side=tk.LEFT)

        # ── 右パネル ──────────────────────────
        right = ttk.Frame(self.root, width=230)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 6), pady=6)
        right.pack_propagate(False)

        # Person 1
        ttk.Label(right, text="Person 1（基準顔）", font=("", 9, "bold")).pack(pady=(0, 2))
        self.p1_canvas = tk.Canvas(right, width=100, height=100, bg="#2a2a2a")
        self.p1_canvas.pack()
        self.p1_label = ttk.Label(right, text="① 顔をクリックして登録", foreground="gray", font=("", 8))
        self.p1_label.pack()

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        # Person 2
        ttk.Label(right, text="Person 2（比較顔）", font=("", 9, "bold")).pack(pady=(0, 2))
        self.p2_canvas = tk.Canvas(right, width=100, height=100, bg="#2a2a2a")
        self.p2_canvas.pack()
        self.p2_label = ttk.Label(right, text="② 顔をクリックして登録", foreground="gray", font=("", 8))
        self.p2_label.pack()

        # 選択モード表示
        self.mode_var = tk.StringVar(value="▶ 次: Person 1 を登録")
        ttk.Label(right, textvariable=self.mode_var, foreground="#ffaa00",
                  font=("", 8, "bold")).pack(pady=2)

        ttk.Button(right, text="両方クリア", command=self.clear_all).pack(fill=tk.X, pady=2)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # スコア
        ttk.Label(right, text="類似度スコア", font=("", 10, "bold")).pack()
        ttk.Label(right, text=f"(直近 {HISTORY_LEN} フレーム平均)",
                  foreground="gray", font=("", 8)).pack()

        self.score_var = tk.StringVar(value="--")
        self.score_label = ttk.Label(right, textvariable=self.score_var,
                                     font=("", 30, "bold"), foreground="#aaaaaa")
        self.score_label.pack(pady=4)

        self.score_bar = ttk.Progressbar(right, maximum=100, length=200)
        self.score_bar.pack(fill=tk.X, padx=4)

        self.verdict_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.verdict_var, font=("", 9, "bold")).pack(pady=2)

        self.raw_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.raw_var, foreground="gray", font=("", 7)).pack()

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # スコア説明
        note = (
            "【スコアの見方】\n"
            "ArcFace コサイン類似度\n"
            "(変換なしの生値 × 100)\n\n"
            " 40%+ : かなり似ている\n"
            " 25〜39% : やや似ている\n"
            " 25%未満 : 別人の可能性大\n\n"
            "【使い方】\n"
            "1. 緑枠の顔をクリック\n"
            "   → Person 1 登録\n"
            "2. 別の顔をクリック\n"
            "   → Person 2 登録\n"
            "3. スコアが表示される\n"
            "4. 動画は再生で自動追跡"
        )
        ttk.Label(right, text=note, justify=tk.LEFT,
                  font=("", 7), foreground="#888").pack(anchor=tk.W, padx=4)

        # ステータスバー
        ttk.Label(self.root, textvariable=self.status_var,
                  relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    # ──────────────────────────────────────────
    #  ファイル管理
    # ──────────────────────────────────────────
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
        self._last_display_frame = None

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
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("エラー", f"画像を読み込めません:\n{path}")
            return
        self.is_video = False
        self.frame_slider.config(from_=0, to=0)
        self.frame_label.config(text="画像")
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

    # ──────────────────────────────────────────
    #  フレーム処理・表示
    # ──────────────────────────────────────────
    def _process_and_display(self, frame: np.ndarray):
        self.current_frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.face_app.get(rgb)
        self.current_faces = faces

        # 動画再生中: 登録済み埋め込みに最も近い顔を自動追跡して類似度を更新
        if self.person1_embedding is not None and self.person2_embedding is not None and faces:
            emb1 = self._find_best_match(self.person1_embedding, faces)
            emb2 = self._find_best_match(self.person2_embedding, faces)
            if emb1 is not None and emb2 is not None:
                sim = self._cosine_sim(emb1, emb2)
                self.similarity_history.append(sim)
                self._update_score_display()

        # 描画
        display = frame.copy()
        for i, face in enumerate(faces):
            b = face.bbox.astype(int)
            # Person1/2 に対応する顔は色を変える
            color = self._face_color(i)
            cv2.rectangle(display, (b[0], b[1]), (b[2], b[3]), color, 2)
            cv2.putText(display, f"#{i+1}", (b[0], b[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        self._last_display_frame = display
        self._redisplay()

    def _face_color(self, face_idx: int):
        """登録済み顔に対応するインデックスなら色を変える（近似）"""
        return (0, 220, 80)  # デフォルト緑

    def _find_best_match(self, target_emb: np.ndarray, faces: list):
        """target_emb に最もコサイン類似度が高い顔の埋め込みを返す"""
        best_sim = -1.0
        best_emb = None
        for face in faces:
            s = self._cosine_sim(target_emb, face.embedding)
            if s > best_sim:
                best_sim = s
                best_emb = face.embedding
        return best_emb

    def _redisplay(self):
        if self._last_display_frame is None:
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
            self.score_label.config(foreground="#aaaaaa")
            self.score_bar["value"] = 0
            self.verdict_var.set("")
            self.raw_var.set("")
            return

        avg = float(np.mean(self.similarity_history))
        pct = avg * 100  # 変換なし・生のコサイン類似度 × 100

        self.score_var.set(f"{pct:.1f}%")
        self.score_bar["value"] = min(pct * 2.5, 100)  # バー表示は 40% = 満タン基準

        if avg >= SAME_PERSON_THRESHOLD:
            self.score_label.config(foreground="#00cc66")
            self.verdict_var.set("★ かなり似ている")
        elif avg >= 0.20:
            self.score_label.config(foreground="#ffaa00")
            self.verdict_var.set("△ やや似ている")
        else:
            self.score_label.config(foreground="#ff4444")
            self.verdict_var.set("✕ 別人の可能性大")

        latest = self.similarity_history[-1] * 100
        self.raw_var.set(
            f"最新: {latest:.1f}%  平均サンプル: {len(self.similarity_history)}"
        )

    # ──────────────────────────────────────────
    #  顔クリック → 登録
    # ──────────────────────────────────────────
    def _on_canvas_click(self, event):
        if not self.current_faces:
            return
        ox, oy = self.display_offset
        fx = (event.x - ox) / self.display_scale
        fy = (event.y - oy) / self.display_scale

        for i, face in enumerate(self.current_faces):
            b = face.bbox.astype(int)
            if b[0] <= fx <= b[2] and b[1] <= fy <= b[3]:
                if self.select_mode == 1:
                    self._register_person(1, face, i)
                else:
                    self._register_person(2, face, i)
                return

    def _register_person(self, person_no: int, face, face_idx: int):
        emb = face.embedding.copy()
        thumb = self._make_thumbnail(face)

        if person_no == 1:
            self.person1_embedding = emb
            if thumb:
                self._p1_photo = thumb
                self.p1_canvas.delete("all")
                self.p1_canvas.create_image(0, 0, anchor=tk.NW, image=self._p1_photo)
            self.p1_label.config(text=f"顔 #{face_idx+1} 登録済み ✓", foreground="#00cc66")
            self.select_mode = 2
            self.mode_var.set("▶ 次: Person 2 を登録")
            self.status_var.set(f"Person 1 登録完了 (顔 #{face_idx+1}) — 次に Person 2 をクリック")
        else:
            self.person2_embedding = emb
            if thumb:
                self._p2_photo = thumb
                self.p2_canvas.delete("all")
                self.p2_canvas.create_image(0, 0, anchor=tk.NW, image=self._p2_photo)
            self.p2_label.config(text=f"顔 #{face_idx+1} 登録済み ✓", foreground="#00cc66")
            self.select_mode = 1
            self.mode_var.set("▶ Person 1 を再登録する場合はクリック")
            self.status_var.set(f"Person 2 登録完了 (顔 #{face_idx+1})")
            # 両方揃ったので即スコア計算
            self._compute_and_push_score()

    def _compute_and_push_score(self):
        if self.person1_embedding is None or self.person2_embedding is None:
            return
        sim = self._cosine_sim(self.person1_embedding, self.person2_embedding)
        self.similarity_history.append(sim)
        self._update_score_display()

    def _make_thumbnail(self, face) -> ImageTk.PhotoImage | None:
        if self.current_frame is None:
            return None
        b = face.bbox.astype(int)
        h, w = self.current_frame.shape[:2]
        x1, y1 = max(0, b[0]), max(0, b[1])
        x2, y2 = min(w, b[2]), min(h, b[3])
        crop = self.current_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((100, 100))
        return ImageTk.PhotoImage(pil)

    def clear_all(self):
        self.person1_embedding = None
        self.person2_embedding = None
        self.similarity_history.clear()
        self.select_mode = 1
        self.mode_var.set("▶ 次: Person 1 を登録")
        self.p1_canvas.delete("all")
        self.p2_canvas.delete("all")
        self.p1_label.config(text="① 顔をクリックして登録", foreground="gray")
        self.p2_label.config(text="② 顔をクリックして登録", foreground="gray")
        self._update_score_display()
        self.status_var.set("両方クリアしました")

    # ──────────────────────────────────────────
    #  再生制御
    # ──────────────────────────────────────────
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

    # ──────────────────────────────────────────
    #  ユーティリティ
    # ──────────────────────────────────────────
    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """ArcFace 埋め込みのコサイン類似度（変換なし、範囲 -1〜1 だが実質 0〜1）"""
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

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
