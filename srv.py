import sys
import os
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import torchaudio  # type: ignore
import time
import torch
import signal
import threading
from contextlib import asynccontextmanager

from cosyvoice.cli.cosyvoice import CosyVoice2
from cosyvoice.utils.file_utils import load_wav


# --- CosyVoice 导入配置 ---
# 💥 确保此路径正确，或者 CosyVoice 已安装
sys.path.append("/data/CosyVoice/third_party/Matcha-TTS") 


# --- 1. 使用 Lifespan 管理 CosyVoice (单例) ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("正在加载 CosyVoice2 模型...")
    try:
        # 💥 确保此模型路径正确
        MODEL_PATH = "/data/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"
        if not os.path.exists(MODEL_PATH):
            print(f"❌ 致命错误：找不到模型路径 {MODEL_PATH}")
            sys.exit(1) 

        cosyvoice = CosyVoice2(
            MODEL_PATH,
            load_jit=False,
            load_trt=False,
            fp16=True,
        )
        app.state.cosyvoice = cosyvoice
        app.state.model_loaded = True
        print("✅ CosyVoice2 模型加载完毕。")
    
    except Exception as e:
        print(f"❌❌❌ 致命错误：无法加载 CosyVoice2 模型。错误： {e}")
        app.state.cosyvoice = None
        app.state.model_loaded = False
        print("服务因模型加载失败而退出。")
        sys.exit(1) 

    yield
    
    # 关闭时清理
    print("服务器正在关闭，释放模型...")
    if hasattr(app.state, 'cosyvoice') and app.state.cosyvoice:
        del app.state.cosyvoice
        torch.cuda.empty_cache()
        print("模型已释放，CUDA 缓存已清空。")


# --- 2. FastAPI 应用 ---
app = FastAPI(title="CosyVoice2 TTS API", lifespan=lifespan)


# --- 3. 健康检查端点 ---
@app.get("/health")
async def health_check(request: Request):
    if getattr(request.app.state, 'model_loaded', False):
        return {"status": "ready"}
    else:
        raise HTTPException(status_code=503, detail="Model is loading, has failed, or has been released")


# --- 4. 优雅关闭端点 ---
def delayed_shutdown():
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGTERM)

@app.post("/shutdown-cosyvoice2-tts")
async def shutdown_server():
    t = threading.Thread(target=delayed_shutdown)
    t.start()
    return {"status": "shutdown initiated"}


# --- 5. 释放模型端点 ---
@app.post("/release-cosyvoice2-tts")
async def release_model(request: Request):
    if getattr(request.app.state, 'cosyvoice', None):
        del request.app.state.cosyvoice
        request.app.state.cosyvoice = None
        request.app.state.model_loaded = False
        torch.cuda.empty_cache()
        return {"status": "model released"}
    else:
        return {"status": "model already released"}


# --- 6. API 请求模型 ---
# 💥 1. 在请求模型中添加 prompt_text 字段
class TTSRequest(BaseModel):
    text: str
    prompt_text: str  # <--- prompt audio 对应 text
    spk_audio_prompt: str
    output_path: str


# --- 7. 主 TTS 端点 (修正 'NoneType' 错误) ---
@app.post("/cosyvoice2-tts") 
async def generate_tts(request: Request, tts_request: TTSRequest):
    start_time = time.time()
    cosyvoice = getattr(request.app.state, 'cosyvoice', None)
    
    if not getattr(request.app.state, 'model_loaded', False) or cosyvoice is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or has been released.")

    if not os.path.exists(tts_request.spk_audio_prompt):
        raise HTTPException(
            status_code=404,
            detail=f"语音提示文件未找到: {tts_request.spk_audio_prompt}",
        )

    try:
        prompt_speech_16k = load_wav(tts_request.spk_audio_prompt, 16000)

        print(f"正在为文本生成 TTS: {tts_request.text[:50]}...")
        
        # 💥 2. 在推理调用中使用传入的 prompt_text
        # 如果传入的是空字符串 ""，它仍然可以工作，但如果能提供真实文本，质量会更好。
        tts_iterator = cosyvoice.inference_zero_shot(
            tts_request.text,
            tts_request.prompt_text, # <--- 使用客户端传来的提示文本
            prompt_speech_16k,
            stream=False,
        )

        saved_file_path = None
        for i, output in enumerate(tts_iterator):
            if "tts_speech" not in output:
                continue
            if i == 0:
                saved_file_path = tts_request.output_path
                save_dir = os.path.dirname(saved_file_path)
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                
                print(f"Saving audio to {saved_file_path}")
                torchaudio.save(
                    saved_file_path, output["tts_speech"], cosyvoice.sample_rate
                )
                break 

        if not saved_file_path:
            raise HTTPException(
                status_code=500, detail="TTS 生成失败，未产生任何输出。"
            )

        end_time = time.time()
        
        return {
            "status": "success",
            "output_path": saved_file_path,
            "duration_seconds": round(end_time - start_time, 2),
        }

    except Exception as e:
        print(f"❌ TTS 生成过程中出错: {e}")
        import traceback
        traceback.print_exc() 
        # 确保返回的错误消息清晰，包含原始错误类型
        raise HTTPException(status_code=500, detail=f"TTS 生成过程中出错: {type(e).__name__}: {str(e)}")


# --- 8. 运行服务器 ---
if __name__ == "__main__":
    print("启动 FastAPI 服务器 (CosyVoice2)，监听 http://127.0.0.1:8066")
    uvicorn.run(app, host="127.0.0.1", port=8066)