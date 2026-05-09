import os
import json
import time
import uuid
import random
import requests
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from PIL import Image, ImageTk
import threading

COMFY_URL = "http://127.0.0.1:8188"

WORKFLOW_TEMPLATE = {
    "3": { 
        "class_type": "LoadImage",
        "inputs": {"image": None}
    },
    "4": {  
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "model.safetensors"}
    },
    "5": { 
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "", "clip": ["4", 1]},
        "_type": "positive"
    },
    "6": {  
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "", "clip": ["4", 1]},
        "_type": "negative"
    },
    "7": {  
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["3", 0], "vae": ["4", 2]}
    },
    "8": {  
        "class_type": "KSampler",
        "inputs": {
            "seed": 42,
            "steps": 25,
            "cfg": 7.0,
            "sampler_name": "dpmpp_2m",
            "scheduler": "karras",
            "denoise": 0.85,
            "model": ["4", 0],
            "positive": ["12", 0], 
            "negative": ["12", 1], 
            "latent_image": ["7", 0]
        }
    },
    "9": {  
        "class_type": "VAEDecode",
        "inputs": {"samples": ["8", 0], "vae": ["4", 2]}
    },
    "10": {  
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "result", "images": ["9", 0]}
    },
    "11": { 
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": "control_v11p_sd15_lineart.pth"}
    },
    "12": { 
        "class_type": "ControlNetApplyAdvanced",
        "inputs": {
            "positive": ["5", 0],
            "negative": ["6", 0],
            "control_net": ["11", 0],
            "image": ["3", 0],
            "strength": 0.5,
            "start_percent": 0.0,
            "end_percent": 1.0
        }
    }
}

class ComfyUIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Приложение для ComfyUI")
        self.root.geometry("1000x800")
        self.root.configure(bg='#f0f0f0')

        self.image_path = None
        self.mask_path = None
        self.result_image_path = None
        self.mode = "controlnet"  

        self.canvas = tk.Canvas(self.root, bg='#f0f0f0')
        self.scrollbar = tk.Scrollbar(self.root, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='#f0f0f0')
        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        self.canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _configure_canvas(event):
            self.canvas.itemconfig(self.canvas_window, width=event.width)
        self.canvas.bind("<Configure>", _configure_canvas)

        self.create_widgets()

    def create_widgets(self):
        frame_load = tk.LabelFrame(self.scrollable_frame, text="1. Загрузите эскиз", bg='#f0f0f0', font=('Arial', 10, 'bold'))
        frame_load.pack(fill='x', padx=10, pady=5)

        self.btn_load = tk.Button(frame_load, text="Выбрать файл", command=self.load_image, bg='#4CAF50', fg='white', font=('Arial', 10))
        self.btn_load.pack(side='left', padx=10, pady=5)

        self.lbl_image_info = tk.Label(frame_load, text="Файл не выбран", bg='#f0f0f0')
        self.lbl_image_info.pack(side='left', padx=10)

        self.preview_label = tk.Label(self.scrollable_frame, bg='#e0e0e0', relief='sunken')
        self.preview_label.pack(pady=5)

        frame_mode = tk.LabelFrame(self.scrollable_frame, text="2. Режим генерации", bg='#f0f0f0', font=('Arial', 10, 'bold'))
        frame_mode.pack(fill='x', padx=10, pady=5)

        self.mode_var = tk.StringVar(value="controlnet")
        rb_cn = tk.Radiobutton(frame_mode, text="Только ControlNet", variable=self.mode_var, value="controlnet",
                               command=self.on_mode_change, bg='#f0f0f0')
        rb_cn.pack(side='left', padx=10)
        rb_inpaint_cn = tk.Radiobutton(frame_mode, text="ControlNet + Inpaint", variable=self.mode_var, value="inpaint_cn",
                                       command=self.on_mode_change, bg='#f0f0f0')
        rb_inpaint_cn.pack(side='left', padx=10)
        rb_inpaint_only = tk.Radiobutton(frame_mode, text="Только Inpaint", variable=self.mode_var, value="inpaint_only",
                                         command=self.on_mode_change, bg='#f0f0f0')
        rb_inpaint_only.pack(side='left', padx=10)

        self.btn_load_mask = tk.Button(frame_mode, text="Загрузить маску (только для Inpaint)", command=self.load_mask,
                                       bg='#FF9800', fg='white', state=tk.DISABLED)
        self.btn_load_mask.pack(side='left', padx=10)
        self.lbl_mask_info = tk.Label(frame_mode, text="", bg='#f0f0f0')
        self.lbl_mask_info.pack(side='left', padx=10)

        frame_model = tk.LabelFrame(self.scrollable_frame, text="Модель (Checkpoint)", bg='#f0f0f0', font=('Arial', 10, 'bold'))
        frame_model.pack(fill='x', padx=10, pady=5)
        
        self.model_var = tk.StringVar(value="model.safetensors")
        self.model_entry = tk.Entry(frame_model, textvariable=self.model_var, width=50)
        self.model_entry.pack(side='left', padx=5, pady=5)
        tk.Label(frame_model, text=".safetensors", bg='#f0f0f0').pack(side='left')

        frame_prompts = tk.LabelFrame(self.scrollable_frame, text="3. Опишите стиль", bg='#f0f0f0', font=('Arial', 10, 'bold'))
        frame_prompts.pack(fill='both', expand=True, padx=10, pady=5)

        tk.Label(frame_prompts, text="Позитивный (что хотите):", bg='#f0f0f0', anchor='w').pack(fill='x', padx=5)
        self.prompt_text = scrolledtext.ScrolledText(frame_prompts, height=4, width=80, font=('Arial', 9))
        self.prompt_text.pack(padx=5, pady=2, fill='both', expand=True)
        self.prompt_text.insert(tk.END, "golf club building, modern architecture, glass and concrete, sharp edges, photorealistic, 8k")
        self.add_paste_menu(self.prompt_text)

        tk.Label(frame_prompts, text="Негативный (чего избегать):", bg='#f0f0f0', anchor='w').pack(fill='x', padx=5)
        self.negative_text = scrolledtext.ScrolledText(frame_prompts, height=3, width=80, font=('Arial', 9))
        self.negative_text.pack(padx=5, pady=2, fill='both', expand=True)
        self.negative_text.insert(tk.END, "blurry, low quality, distorted, deformed, ugly, cartoon, sketch, watermark, text, extra buildings, people, cars, trees, poles, sticks")
        self.add_paste_menu(self.negative_text)

        frame_params = tk.LabelFrame(self.scrollable_frame, text="4. Настройки генерации", bg='#f0f0f0', font=('Arial', 10, 'bold'))
        frame_params.pack(fill='x', padx=10, pady=5)

        row = 0
        tk.Label(frame_params, text="Seed (0 = случайный):", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.seed_var = tk.IntVar(value=42)
        self.seed_spin = tk.Spinbox(frame_params, from_=0, to=2**32-1, textvariable=self.seed_var, width=15)
        self.seed_spin.grid(row=row, column=1, padx=5, pady=5, sticky='w')
        row += 1

        tk.Label(frame_params, text="CFG (масштаб): 1.0 – 20.0", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.cfg_slider = tk.Scale(frame_params, from_=1.0, to=20.0, resolution=0.5, orient=tk.HORIZONTAL, length=300)
        self.cfg_slider.set(7.0)
        self.cfg_slider.grid(row=row, column=1, padx=5, pady=5)
        row += 1

        tk.Label(frame_params, text="Сила изменения (denoise): 0.3 – 1.0", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.denoise_slider = tk.Scale(frame_params, from_=0.3, to=1.0, resolution=0.01, orient=tk.HORIZONTAL, length=300)
        self.denoise_slider.set(0.95)
        self.denoise_slider.grid(row=row, column=1, padx=5, pady=5)
        row += 1

        tk.Label(frame_params, text="Сила ControlNet: 0.0 – 1.0", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.cn_strength = tk.Scale(frame_params, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, length=300)
        self.cn_strength.set(0.5)
        self.cn_strength.grid(row=row, column=1, padx=5, pady=5)
        row += 1

        tk.Label(frame_params, text="Шаги (steps): 1-100", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.steps_var = tk.IntVar(value=50)
        self.steps_spin = tk.Spinbox(frame_params, from_=1, to=100, textvariable=self.steps_var, width=10)
        self.steps_spin.grid(row=row, column=1, padx=5, pady=5, sticky='w')
        row += 1

        tk.Label(frame_params, text="Сэмплер (sampler):", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.sampler_var = tk.StringVar(value="dpmpp_2m")
        self.sampler_combo = ttk.Combobox(frame_params, textvariable=self.sampler_var, 
                                          values=["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "lms", "ddim", "uni_pc", "dpm_fast"], width=15)
        self.sampler_combo.grid(row=row, column=1, padx=5, pady=5, sticky='w')
        row += 1

        tk.Label(frame_params, text="Scheduler (планировщик):", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.scheduler_var = tk.StringVar(value="karras")
        self.scheduler_combo = ttk.Combobox(frame_params, textvariable=self.scheduler_var,
                                            values=["normal", "karras", "exponential", "sgm_uniform", "simple"], width=15)
        self.scheduler_combo.grid(row=row, column=1, padx=5, pady=5, sticky='w')
        row += 1

        tk.Label(frame_params, text="Расширение маски (grow_mask_by): 0-20", bg='#f0f0f0').grid(row=row, column=0, padx=5, pady=5, sticky='w')
        self.grow_mask_var = tk.IntVar(value=8)
        self.grow_mask_spin = tk.Spinbox(frame_params, from_=0, to=20, textvariable=self.grow_mask_var, width=10)
        self.grow_mask_spin.grid(row=row, column=1, padx=5, pady=5, sticky='w')
        row += 1

        frame_params.columnconfigure(0, weight=1)
        frame_params.columnconfigure(1, weight=1)

        self.btn_generate = tk.Button(self.scrollable_frame, text="СГЕНЕРИРОВАТЬ", command=self.generate,
                                      bg='#2196F3', fg='white', font=('Arial', 12, 'bold'), height=2)
        self.btn_generate.pack(pady=10, fill='x', padx=10)

        self.status_label = tk.Label(self.scrollable_frame, text="Готов", fg='green', bg='#f0f0f0', font=('Arial', 9))
        self.status_label.pack()

        self.result_label = tk.Label(self.scrollable_frame, bg='#e0e0e0', relief='sunken')
        self.result_label.pack(pady=10, padx=10, fill='both', expand=True)

    def add_paste_menu(self, text_widget):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Вставить", command=lambda: text_widget.event_generate("<<Paste>>"))
        def show_menu(event):
            menu.post(event.x_root, event.y_root)
        text_widget.bind("<Button-3>", show_menu)

    def on_mode_change(self):
        self.mode = self.mode_var.get()
        if self.mode in ("inpaint_cn", "inpaint_only"):
            self.btn_load_mask.config(state=tk.NORMAL)
        else:
            self.btn_load_mask.config(state=tk.DISABLED)
            self.mask_path = None
            self.lbl_mask_info.config(text="")

    def load_mask(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")])
        if file_path:
            self.mask_path = file_path
            self.lbl_mask_info.config(text=os.path.basename(file_path))
        else:
            self.mask_path = None
            self.lbl_mask_info.config(text="")

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")])
        if file_path:
            self.image_path = file_path
            self.lbl_image_info.config(text=os.path.basename(file_path))
            img = Image.open(file_path)
            img.thumbnail((300, 300))
            photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=photo, width=img.width, height=img.height)
            self.preview_label.image = photo

    def upload_image_to_comfy(self, image_path):
        url = f"{COMFY_URL}/upload/image"
        with open(image_path, "rb") as f:
            files = {"image": f}
            response = requests.post(url, files=files)
        if response.status_code == 200:
            return response.json()["name"]
        else:
            raise Exception(f"Ошибка загрузки изображения: {response.text}")

    def queue_prompt(self, workflow):
        url = f"{COMFY_URL}/prompt"
        response = requests.post(url, json={"prompt": workflow})
        if response.status_code == 200:
            return response.json()["prompt_id"]
        else:
            raise Exception(f"Ошибка отправки: {response.text}")

    def get_history(self, prompt_id, timeout=3600):
        url = f"{COMFY_URL}/history/{prompt_id}"
        start = time.time()
        while True:
            if time.time() - start > timeout:
                raise Exception("Превышено время ожидания генерации (1 час).")
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    history = response.json()
                    if prompt_id in history:
                        return history[prompt_id]
            except:
                pass
            time.sleep(1)

    def generate(self):
        if not self.image_path:
            messagebox.showerror("Ошибка", "Сначала загрузите эскиз!")
            return
        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showerror("Ошибка", "Введите позитивный промпт!")
            return
        if self.mode in ("inpaint_cn", "inpaint_only") and not self.mask_path:
            messagebox.showerror("Ошибка", "Для режима Inpaint необходимо загрузить маску!")
            return

        negative = self.negative_text.get("1.0", tk.END).strip()
        seed = self.seed_var.get()
        if seed == 0:
            seed = random.randint(1, 2**32-1)
        cfg = self.cfg_slider.get()
        denoise = self.denoise_slider.get()
        cn_strength = self.cn_strength.get()
        steps = self.steps_var.get()
        sampler = self.sampler_var.get()
        scheduler = self.scheduler_var.get()
        grow_mask = self.grow_mask_var.get()
        model_name = self.model_var.get().strip()
        if not model_name.endswith('.safetensors'):
            model_name += '.safetensors'

        self.btn_generate.config(state=tk.DISABLED)
        self.status_label.config(text="Генерация... (может занять несколько минут)", fg="orange")
        self.root.update()

        thread = threading.Thread(target=self.do_generate, args=(prompt, negative, seed, cfg, denoise, cn_strength, steps, sampler, scheduler, grow_mask, model_name))
        thread.start()

    def do_generate(self, prompt, negative, seed, cfg, denoise, cn_strength, steps, sampler, scheduler, grow_mask, model_name):
        try:
            uploaded_name = self.upload_image_to_comfy(self.image_path)
            workflow = json.loads(json.dumps(WORKFLOW_TEMPLATE))
            
            for node in workflow.values():
                if node["class_type"] == "CheckpointLoaderSimple":
                    node["inputs"]["ckpt_name"] = model_name
                if node["class_type"] == "LoadImage" and node["inputs"].get("image") is None:
                    node["inputs"]["image"] = uploaded_name
                if node["class_type"] == "CLIPTextEncode":
                    if node.get("_type") == "positive":
                        node["inputs"]["text"] = prompt
                    else:
                        node["inputs"]["text"] = negative
                if node["class_type"] == "KSampler":
                    node["inputs"]["seed"] = seed
                    node["inputs"]["cfg"] = cfg
                    node["inputs"]["denoise"] = denoise
                    node["inputs"]["steps"] = steps
                    node["inputs"]["sampler_name"] = sampler
                    node["inputs"]["scheduler"] = scheduler

            if self.mode == "controlnet":
                for node in workflow.values():
                    if node["class_type"] == "ControlNetApplyAdvanced":
                        node["inputs"]["strength"] = cn_strength

            elif self.mode == "inpaint_cn":
                for node in workflow.values():
                    if node["class_type"] == "ControlNetApplyAdvanced":
                        node["inputs"]["strength"] = cn_strength
                mask_name = self.upload_image_to_comfy(self.mask_path)
                workflow["13"] = {
                    "class_type": "LoadImageMask",
                    "inputs": {
                        "image": mask_name,
                        "channel": "red"
                    }
                }
                workflow["7"] = {
                    "class_type": "VAEEncodeForInpaint",
                    "inputs": {
                        "pixels": ["3", 0],
                        "vae": ["4", 2],
                        "mask": ["13", 0],
                        "grow_mask_by": grow_mask
                    }
                }

            elif self.mode == "inpaint_only":
                for node in workflow.values():
                    if node["class_type"] == "ControlNetApplyAdvanced":
                        node["inputs"]["strength"] = 0.0
                mask_name = self.upload_image_to_comfy(self.mask_path)
                workflow["13"] = {
                    "class_type": "LoadImageMask",
                    "inputs": {
                        "image": mask_name,
                        "channel": "red"
                    }
                }
                workflow["7"] = {
                    "class_type": "VAEEncodeForInpaint",
                    "inputs": {
                        "pixels": ["3", 0],
                        "vae": ["4", 2],
                        "mask": ["13", 0],
                        "grow_mask_by": grow_mask
                    }
                }

            prompt_id = self.queue_prompt(workflow)
            history = self.get_history(prompt_id)
            outputs = history.get("outputs", {})
            for node_id, out in outputs.items():
                if "images" in out:
                    image_data = out["images"][0]
                    filename = image_data["filename"]
                    img_url = f"{COMFY_URL}/view?filename={filename}"
                    img_data = requests.get(img_url).content
                    temp_path = f"temp_{uuid.uuid4()}.png"
                    with open(temp_path, "wb") as f:
                        f.write(img_data)
                    self.result_image_path = temp_path
                    self.root.after(0, self.show_result, temp_path)
                    self.root.after(0, self.status_label.config, {"text": "Готово!", "fg": "green"})
                    return
            raise Exception("Не удалось найти выходное изображение в outputs")
        except Exception as e:
            self.root.after(0, messagebox.showerror, "Ошибка", str(e))
            self.root.after(0, self.status_label.config, {"text": "Ошибка", "fg": "red"})
        finally:
            self.root.after(0, self.btn_generate.config, {"state": tk.NORMAL})

    def show_result(self, img_path):
        img = Image.open(img_path)
        img.thumbnail((500, 500))
        photo = ImageTk.PhotoImage(img)
        self.result_label.config(image=photo)
        self.result_label.image = photo

if __name__ == "__main__":
    root = tk.Tk()
    app = ComfyUIApp(root)
    root.mainloop()