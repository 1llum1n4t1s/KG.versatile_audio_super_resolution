"""Gradio 画面を起動し、example の音声を送信して 48 kHz の出力を確かめる driver。

モデルは読み込まず、推論だけを「入力をそのまま返す」代役にする (読み込み・リサンプル・
分割・クロスフェード・画面は本物のコード)。リポジトリ直下から uv で実行する。
"""

import argparse
import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = Path(tempfile.gettempdir()) / "run-skills" / "KG.versatile_audio_super_resolution"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="出力先フォルダ")
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # import より前に設定する。モデルの取得と利用状況の送信を止める
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["GRADIO_TEMP_DIR"] = str(out / "gradio")
    sys.path.insert(0, str(REPO))

    import soundfile as sf
    from playwright.sync_api import sync_playwright

    import app

    # 入力は 16 kHz にして、出力が 48 kHz へ変わることを確かめる
    data, rate = sf.read(REPO / "example" / "speech.wav", dtype="float32")
    source = out / "input_16k.wav"
    sf.write(source, data[: rate * 8 : rate // 16000], 16000)

    app._get_model = lambda name: object()
    app.super_resolution_batch = lambda model, chunks, *a, **k: [c.copy() for c in chunks]

    results = []
    inference = app.inference

    @functools.wraps(inference)
    def recording(*args, **kwargs):
        result = inference(*args, **kwargs)
        results.append(result)
        return result

    app.inference = recording
    interface = app.create_interface()
    _, url, _ = interface.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)

    profile = out / "chrome-profile"
    shutil.rmtree(profile, ignore_errors=True)
    profile.mkdir()
    # 省くと Chrome が Windows の空パスワードを確認しに行き、アカウントがロックされ得る
    (profile / "Local State").write_text(
        '{"password_manager":{"os_password_blank":false,'
        '"os_password_last_changed":"9223372036854775000"}}',
        encoding="utf-8",
    )
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch_persistent_context(
                str(profile), channel="chrome", headless=True,
                viewport={"width": 1200, "height": 900},
            )
            page = browser.new_page()
            page.goto(url)
            page.locator("input[type=file]").set_input_files(str(source))
            page.get_by_role("button", name="Play").first.wait_for()
            page.get_by_role("button", name="Submit").click()
            # 出力欄に波形の再生ボタンが出ると 2 つになる
            page.get_by_role("button", name="Play").nth(1).wait_for(timeout=60_000)
            page.wait_for_timeout(1000)
            shot = out / "ui.png"
            page.screenshot(path=str(shot), full_page=True)
            browser.close()
    finally:
        interface.close()

    output_rate, output = results[0]
    print(f"input: 16000 Hz {sf.info(source).frames} samples")
    print(f"output: {output_rate} Hz {len(output)} samples")
    assert output_rate == 48000 and len(output) == sf.info(source).frames * 3
    print(f"OK: {shot}")


if __name__ == "__main__":
    main()
