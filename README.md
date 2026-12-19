# irodori-cpu-server
irodori-cpu を docker で常駐させ OpenAI API text to speech のプロトコルで通信を行う、docker compose ラッパーです

開発中のため対応していない機能が一部あります

# 起動方法
```bash
docker compose build
docker compose up
```

デフォルトだと `IP: 0.0.0.0` `PORT: 8080` で起動します

任意の値で `.env` を書き換えてください

# 設定
## 声色の設定

***音声のライセンスに従ってください***

voices ディレクトリに .wav ファイルを配置してください

起動時に声色の gguf を生成します

声色の設定は `.env` の `IRODORI_VOICE` に `IRODORI_VOICE={wav ファイルの .wav なしのファイル名}` をしていしてください

例: `woman.wav` を `voices` に配置した場合 `IRODORI_VOICE=woman` と指定してください


# ライセンス
Apache License 2.0 です

中核の機能を有している irodori-cpu と TTS model ファイルに依存します

また使用する音声のライセンスに依存します

# 謝辞
irodori-cpu を公開していただいている nyosegawa 氏に感謝申し上げます

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu)
