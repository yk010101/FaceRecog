# Face Similarity Comparison App — セットアップ & 実行手順

## 動作環境
- Python 3.10 以上
- Windows 10/11（Mac/Linux でも動作可）
- GPU は任意（CUDA 対応 GPU があると処理が速い）

---

## 1. Python 環境を作る（conda を使う場合）

```powershell
conda create -n facerecog python=3.10 -y
conda activate facerecog
```

uv を使う場合:
```powershell
uv venv .venv --python 3.10
.venv\Scripts\Activate.ps1
```

---

## 2. 依存パッケージをインストール

```powershell
pip install -r requirements.txt
```

### GPU (NVIDIA CUDA) を使いたい場合
`requirements.txt` の `onnxruntime` を `onnxruntime-gpu` に変えてから実行:
```powershell
pip install onnxruntime-gpu opencv-python Pillow numpy insightface
```

---

## 3. InsightFace モデルの自動ダウンロード

初回起動時、`buffalo_l` モデル（約 500MB）が自動的にダウンロードされます。  
保存先: `C:\Users\<ユーザー名>\.insightface\models\buffalo_l\`

事前にダウンロードしたい場合:
```powershell
python -c "from insightface.app import FaceAnalysis; a = FaceAnalysis(); a.prepare(ctx_id=0)"
```

---

## 4. アプリを起動する

```powershell
python face_comparison_app.py
```

---

## 5. 使い方

### ステップ 1 — ファイルを追加
- 左上「ファイル追加」ボタン → 比較したい画像/動画を **複数一気に選択** して OK

### ステップ 2 — 基準顔を登録
- リストからファイルをクリックして開く
- 画面に **緑の枠** で顔が検出される
- 比較の基準にしたい顔の枠を **クリック**  
  → 右パネルにサムネイルが表示され「登録済み」になる

### ステップ 3 — 他ファイルと比較
- リストの別ファイルをクリック
- 動画なら「▶ 再生」or「1フレーム→」で送る
- 右パネルのスコア（0〜100%）が **直近10フレーム平均の類似度** を示す

### スコアの見方
| スコア | 目安 |
|--------|------|
| 80% 以上 | 非常に似ている（同一人物の可能性大） |
| 60〜79% | やや似ている |
| 60% 未満 | 別人の可能性が高い |

※ InsightFace の cosine 類似度を [0,1] → [0,100%] に変換した値です。

---

## トラブルシューティング

### `onnxruntime` 関連のエラー
```powershell
pip install --upgrade onnxruntime
```

### `insightface` インストール失敗（ビルドエラー）
Visual C++ Build Tools が必要な場合があります:
https://visualstudio.microsoft.com/visual-cpp-build-tools/

または conda でインストール:
```powershell
conda install -c conda-forge insightface
```

### GPU が認識されない
CUDA バージョンに合った `onnxruntime-gpu` が必要です:
```powershell
pip install onnxruntime-gpu
```
