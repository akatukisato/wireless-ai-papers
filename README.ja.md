# 無線×AIの論文を、動かして確かめる

[English](README.md) | 日本語

> **In English:** runnable reproductions of recent wireless and AI papers. This is the beginner-friendly Japanese guide.

## ここは何をする場所？

世界の研究者は、新しいアイデアを「論文」という文章で発表します。でも、読むだけでは本当にうまくいくのか分かりにくいものです。

ここでは、**無線（電波で情報を送る技術）とAIの新しい論文を選び、プログラムを作って、本当にそうなるかを確かめています。** 作ったものは、だれでも無料で使えます。

それぞれの論文について、次のことを説明します。

- どんなアイデアか
- 確かめた結果はどうだったか、論文の結果とくらべて妥当か（理由も書く。分からないことは「不明」と書く）
- 小さなチップに載せると、どれくらい手間がかかるか

## 確かめた論文

| 論文 | どんな内容？ | 説明書 |
|---|---|---|
| UniChirp（IEEE SECON 2026） | LoRaのとても弱い電波から、数字を読み取る。2つに分かれた信号のタイミングのずれを予想し、そろえて足す | [やさしい説明を読む](papers/unichirp-secon2026/README.ja.md) |
| DeRa（ACM MobiCom 2026） | LoRa（少ない電池で遠くまで届く無線）の弱い電波の読み方。2つに分かれた信号を、計算でタイミングをそろえて足す。UniChirpを手直しした方法（ずれを合図で測ってそろえる「青の方法」）や、AIで雑音を消す「NELoRa」と勝負 | [やさしい説明を読む](papers/dera-mobicom2026/README.ja.md) |
| 材料を選ぶAIのDPD（arXiv 2607.15441、2026年） | 電波を強くする機械（アンプ）のゆがみを、少ない計算で先回りして直す | [やさしい説明を読む](papers/fsnn-dpd-2026/README.ja.md) |

## 新しい方法の提案

論文にはない方法を考えて、試したものです。似た研究と、調べきれなかったことも書いています。**この2つは、考え方と結果だけをのせています。本体のプログラムは公開していません**（下の「公開していない部分」）。

| 提案 | どんな内容？ | 説明書 |
|---|---|---|
| 丸め誤差を追い出すDPD | アンプのゆがみ直し（DPD）を8ビットの粗い計算でしても、となりの電波へのもれを増やしにくくする | [やさしい説明を読む](proposals/dpd-noise-shaping/README.ja.md) |
| じゃまのいるマス目だけを弱める | 時間と高さのマス目に分けて、じゃまな電波のいるマスだけを弱める。別の機械の電波が混ざっても、LoRaを読み取る | [やさしい説明を読む](proposals/lora-path-mask/README.ja.md) |

## 機械に組み込みやすい形

| 形 | どんな内容？ | 説明書 |
|---|---|---|
| 整数だけで動くDPDのC言語版 | アンプのゆがみ直しを、小数を使わずに計算する。小さく、ほかの機械に移しやすい | [やさしい説明を読む](ports/gmp-dpd-c/README.ja.md) |
| GNU RadioのDPD部品 | 無線機をつなぎ絵で作る無料の道具「GNU Radio」で、アンプのゆがみ直しを置くだけで使える | [やさしい説明を読む](ports/gmp-dpd-gnuradio/README.ja.md) |
| SionnaのDPD部品 | 5Gなどの電波をパソコンの中でまねる無料の道具「Sionna」で、「ゆがむまねアンプ」と、そのゆがみ直しを使える | [やさしい説明を読む](ports/gmp-dpd-sionna/README.ja.md) |

## 公開していない部分

このリポジトリでは、**一部のコードを公開していません。**

- **2つの提案の本体と、その実験プログラム。** 丸め誤差を追い出すDPDと、じゃまに強いLoRa受信機です。結果の数字とグラフはのせていますが、ここにあるコードだけでは確かめられません。
- **論文2（材料を選ぶAIのDPD）の、PNNとFSNNというAIのコード。** 使っている部品に特許があるためです。前に測った結果はのせています。

それ以外のプログラムは、このまま動かせます。

## どのファイルが何をしているの？

| ファイル | 何をしている？ | English |
|---|---|---|
| `README.md`、`README.ja.md` | 全体の説明書（英語と日本語） | Guides in English and Japanese |
| `papers/` | 論文ごとのフォルダ。中のファイルの説明は、それぞれの説明書にある | One folder per paper |
| `proposals/` | 新しい方法の提案ごとのフォルダ。考え方と結果、比べた相手のプログラムがある | One folder per proposal |
| `ports/` | 機械に組み込みやすい形にしたもののフォルダ | Versions for real devices |
| `src/loratk/` | LoRaの論文で使う、共通の部品を入れた箱 | Shared building blocks |
| `src/loratk/__init__.py` | 「ここは部品の箱です」とPythonに教える目印 | Marks the folder as a package |
| `src/loratk/phy.py` | LoRaの電波を作り、機械のずれと雑音を混ぜる | LoRa waveform, impairments and noise |
| `src/loratk/theory.py` | 「これより良くはならない」という限界を計算する | Theoretical limit |
| `src/loratk/fixedpoint.py` | 小さなチップの、目の粗い計算をまねする | Fixed-point arithmetic models |
| `src/dpdtk/` | DPDの公開プログラム「OpenDPD」に足す部品を入れた箱。中のファイルの説明は、[DPDの説明書](papers/fsnn-dpd-2026/README.ja.md#9-どのファイルが何をしているの)にある | Predistortion add-on for OpenDPD |
| `pyproject.toml` | 必要な部品などを書いた設定 | Package settings and dependencies |
| `.github/workflows/test.yml` | 変更のたびに、GitHubで自動の答え合わせをする設定 | Runs the tests on GitHub |
| `.github/workflows/windows.yml` | GNU Radioの部品を、Windowsでも確かめる設定 | Tests the GNU Radio block on Windows |
| `.gitignore` | 保存しなくてよいファイルの一覧 | Files Git should not store |
| `LICENSE` | 使うときのルール（Apache-2.0）。正式な文章なので英語のまま | Licence text, kept in the original |
| `NOTICE` | もとにした論文、データ、道具の名前と、そのルール | Sources and their licences |

プログラムの中の説明も、英語と日本語の両方で書いています。

## 動かす準備

Python 3.10以上が必要です（DPDは3.11以上）。

```sh
pip install -e ".[dev]"   # 必要な部品を入れる
pip install -e ".[dev,dpd]"  # DPDも動かしたい人は、こちら（OpenDPDとPyTorchも入る。大きい）
pytest                    # 正しく動くか、答え合わせをする
```

最後に `passed` と出れば成功です。

## 約束ごと

- 個人のプロジェクトで、所属組織とも論文の著者とも無関係です。
- だれでも見られる情報だけを使っています。
- 質問はGitHubのissue（質問や相談を書きこむ場所）にお願いします。答えもみんなが読めるようにするためです。
- プログラムは[Apache-2.0](LICENSE)のルールで使えます。もとにした論文やデータは[NOTICE](NOTICE)に書いています。ただし、ほかの人が持っている特許（LoRaの方式など）を使う許可は含みません。
