from modelscope import snapshot_download
import os

# 创建模型存放目录
os.makedirs('pretrained_models', exist_ok=True)

# 下载 CosyVoice 3.0 核心模型 (推荐)
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')

# (可选) 下载 CosyVoice 2.0 及其他旧版本
# snapshot_download('iic/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')

# (可选) 下载 TTS 前端处理增强包 (推荐下载，提升文本归一化效果)
snapshot_download('iic/CosyVoice-ttsfrd', local_dir='pretrained_models/CosyVoice-ttsfrd')