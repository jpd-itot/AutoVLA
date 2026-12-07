import torch, glob
from peft import LoraConfig, TaskType, get_peft_model
from tools.run_sft import load_config
from models.autovla import SFTAutoVLA
config = load_config('./config/training/qwen2.5-vl-3B-mix-sft.yaml')
model = SFTAutoVLA(config)
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=['q_proj', 'v_proj', 'k_proj', 'o_proj'],
    r=8, lora_alpha=8, lora_dropout=0.1, bias='none'
)
model.autovla.vlm = get_peft_model(model.autovla.vlm, lora_config)
ckpt_path = sorted(glob.glob('runs/sft/2026-12-07_06-05-52/*.ckpt'))[-1]
print('Loading:', ckpt_path)
ckpt = torch.load(ckpt_path, map_location='cpu')
model.load_state_dict(ckpt['state_dict'], strict=True)
model.autovla.vlm = model.autovla.vlm.merge_and_unload()
torch.save({'state_dict': model.state_dict()}, 'runs/sft/sft_merged.ckpt')
print('Saved: runs/sft/sft_merged.ckpt')
