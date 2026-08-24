"""
Part 1 (v4) - Single-Image Generative Model, identity-locked
Switched from plain IP-Adapter-FaceID to IP-Adapter-FaceID-PlusV2.

Plain FaceID conditions ONLY on a 512-d ArcFace identity vector -- an
abstract "who is this" code with almost no structural/appearance info.
At the guidance scales needed for good prompt adherence, the text branch
dominates and the model hallucinates face shape, and sometimes even
gender, from the prompt. PlusV2 adds a CLIP image embedding of the actual
face crop, which grounds appearance/structure directly instead of leaving
it to the text branch to guess.

    pip install diffusers>=0.24 transformers accelerate torch torchvision \
                insightface onnxruntime opencv-python pillow numpy huggingface_hub
    pip install git+https://github.com/tencent-ailab/IP-Adapter.git

    # Needs internet access on first run (downloads ~4GB base model +
    # ~120MB IP-Adapter-FaceID-PlusV2 checkpoint + LoRA + the CLIP-H image
    # encoder (~2.5GB) from Hugging Face). Run on Colab/local GPU, not a
    # sandbox without GPU/HF access.

Usage:
    python part1_generative_variations.py --seed my_face.jpg --out classA_gen --n 520 --label classA --hair_desc "short black twisted dreadlocks"
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DDIMScheduler
from huggingface_hub import hf_hub_download
from insightface.app import FaceAnalysis
from ip_adapter.ip_adapter_faceid import IPAdapterFaceIDPlus

LIGHTING_PROMPTS = [
    "portrait photo, soft natural daylight, face clearly lit",
    "portrait photo, warm golden-hour light, gentle side shadow, face clearly visible",
    "portrait photo, bright even studio light, high key, face clearly lit",
    "portrait photo, dim indoor tungsten lighting, face still clearly visible",
    "portrait photo, overcast diffuse daylight, soft shadows, even exposure",
    "portrait photo, cool blue-toned window light, face clearly visible",
    "portrait photo, mild side lighting from the left, face mostly lit",
    "portrait photo, bright direct on-camera flash lighting, face clearly lit",
]
# Deliberately no strong "backlit / rim light" prompt -- on this checkpoint
# it produces near-silhouette, lens-flare shots with most of the face in
# shadow. Useless for a face classifier regardless of identity fidelity.

# Small pose offsets. FaceIDPlusV2 tolerates modest yaw/tilt language
# without breaking identity the way plain FaceID does, but keep these
# mild -- large pose changes still degrade the face crop used for the
# CLIP image branch.
POSE_PROMPTS = [
    "facing camera directly",
    "head turned slightly to the left",
    "head turned slightly to the right",
    "head turned noticeably to the left, three-quarter view",
    "head turned noticeably to the right, three-quarter view",
    "chin tilted slightly down",
    "chin tilted slightly up",
    "head tilted slightly to one side",
    "head tilted noticeably to the left shoulder",
    "head tilted noticeably to the right shoulder",
    "head slightly turned and tilted, casual candid angle",
]

# Gaze direction, independent of head pose above -- eyes looking a
# different direction than the head is facing is a distinct, realistic
# variation (e.g. head forward but eyes glancing aside) and matters for
# an authenticator that needs to handle off-gaze webcam frames.
GAZE_PROMPTS = [
    "eyes looking directly at camera",
    "eyes looking slightly to the side, away from camera",
    "eyes looking slightly upward",
    "eyes looking slightly downward",
    "eyes glancing off to the side, candid look",
]

# Minor scale/framing variation.
SCALE_PROMPTS = [
    "close-up headshot",
    "head and shoulders portrait",
    "medium close-up portrait, slightly further back",
]

# Background variety -- reusing "neutral background" in every lighting
# prompt was flattening visual diversity even when pose/lighting differed.
BACKGROUND_PROMPTS = [
    "plain neutral studio background",
    "softly blurred indoor background",
    "plain light gray background",
    "softly blurred outdoor background, bokeh",
    "plain off-white background",
]

# Small, natural expression variation. Kept subtle -- large expression
# changes (wide grin, shouting) distort landmark geometry enough to hurt
# the ArcFace similarity gate and don't reflect realistic auth-time input.
EXPRESSION_PROMPTS = [
    "neutral expression",
    "slight relaxed smile",
    "calm neutral expression",
    "soft natural expression",
]

# Explicit gender anchor injected into the positive prompt based on the
# seed photo's detected gender. This matters more than the negative-prompt
# terms below: at the guidance levels needed for prompt adherence, an
# *absent* gender word leaves it to the model to guess from weak identity
# signal, while an explicit word in the positive prompt competes directly
# and usually wins.
GENDER_WORD = {1: "man", 0: "woman"}

NEGATIVE_PROMPT = (
    "monochrome, lowres, bad anatomy, worst quality, low quality, "
    "distorted face, extra limbs, cartoon, painting, text, watermark, blurry, "
    "jewelry, rings, extra earrings, frame, border, vignette, "
    "silhouette, lens flare, backlit, rim light, dramatic shadow, underexposed face, "
    "different hairstyle, changed hair length, bald, different person, holding objects, props, "
    "opposite gender, gender swap, androgynous, different bone structure, "
    "different ethnicity, different skin tone, lighter skin, pale skin, skin lightening, "
    "different jawline, different eye shape, "
    "different face shape, different nose shape"
)

BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"
IP_ADAPTER_REPO = "h94/IP-Adapter-FaceID"
IP_ADAPTER_WEIGHT = "ip-adapter-faceid-plusv2_sd15.bin"
IMAGE_ENCODER = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

# ArcFace cosine similarity floor. Plain-FaceID same-identity pairs often
# only reach ~0.4-0.5; PlusV2's stronger conditioning makes 0.55-0.6+
# realistic for near-frontal faces -- but off-angle poses and averted gaze
# (added above) naturally pull ArcFace similarity down a bit even for a
# correct identity, since alignment gets harder. Eased slightly from 0.58
# to avoid rejecting good three-quarter/tilted shots.
SIMILARITY_THRESHOLD = 0.52
MIN_FACE_BRIGHTNESS = 55     # 0-255 scale; below this the face is too dark to be useful
MAX_RETRIES_PER_IMAGE = 8

# Lab-space color distance floor for the skin-tone gate. Generous on
# purpose: LIGHTING_PROMPTS deliberately varies exposure and color
# temperature (tungsten, flash, blue window light, etc.), which shifts
# measured skin color somewhat even for a correct, unbiased generation --
# too tight a threshold would just reject good images for the wrong
# reason. This is tuned to catch the "drifted toward a different skin
# tone entirely" failure mode, not to demand an exact color match.
SKIN_TONE_DELTA_E_THRESHOLD = 22.0

# CLIP-image-branch strength. Sweep this (0.6 / 0.8 / 1.0 / 1.2) on a
# handful of test generations before committing to a full run -- it
# matters more for fidelity than prompt wording does.
# CLIP-image-branch strength (structural embedding used in the "shortcut"
# path). Sweep this (0.6 / 0.8 / 1.0 / 1.2) on a handful of test
# generations -- it matters more for fidelity than prompt wording does.
S_SCALE = 0.85

# Cross-attention adapter weight -- THIS is the main lock on pose/lighting/
# background, separate from s_scale above. It controls how strongly the
# reference image's conditioning overrides EVERY cross-attention layer in
# the UNet, not just identity-related ones. It was implicitly defaulting
# to 1.0 (full override) by never being passed to generate() -- at 1.0 the
# reference photo's pose, tilt, and lighting get baked in alongside
# identity, which is why prompt terms for tilt/lighting/gaze were being
# ignored regardless of guidance_scale. Lowering this is what actually
# frees up pose/lighting/tilt to vary; s_scale and this together determine
# overall identity fidelity, but this one costs you compositional
# freedom, not just fidelity.
ADAPTER_SCALE = 0.6

# Gender is now enforced by the hard gate in run_once(), so guidance no
# longer needs to be starved to protect against gender drift -- raise it
# so pose/lighting/background/expression/gaze prompt terms actually get
# expressed instead of being drowned out by identity conditioning.
GUIDANCE_RANGE = (6.5, 8.5)


def get_face_app():
    # CPU is fine -- these are small detection/recognition models, not the
    # diffusion UNet. Not worth fighting onnxruntime-gpu's separate CUDA
    # Toolkit/cuDNN requirement for this step.
    # buffalo_l bundles a genderage model alongside detection/recognition,
    # which we use below as a hard gate against gender-flip generations --
    # cosine similarity alone does not reliably catch this failure mode.
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def get_face_attrs(face_app, image_path_or_array):
    """Returns (embedding, bbox, gender) for the largest detected face.
    gender is 0=female, 1=male (insightface's genderage convention), or
    None if the attribute model didn't run."""
    img = image_path_or_array
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
    elif isinstance(img, Image.Image):
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    faces = face_app.get(img)
    if not faces:
        return None, None, None
    faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    face = faces[0]
    gender = getattr(face, "gender", None)
    return face.normed_embedding, face.bbox, gender


# Kept for compatibility with anywhere just embedding+bbox is needed.
def get_embedding_and_bbox(face_app, image_path_or_array):
    emb, bbox, _ = get_face_attrs(face_app, image_path_or_array)
    return emb, bbox


def get_face_crop(image_path_or_array, bbox, target_size=224, margin=0.25):
    """Tight square crop around the face bbox, with a small margin, for the
    CLIP image-encoder branch. A loose crop pulls in background/hair
    context that muddies both the identity embedding and this crop."""
    img = image_path_or_array
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(img, Image.Image):
        img = np.array(img.convert("RGB"))

    x1, y1, x2, y2 = [float(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w / 2, y1 + h / 2
    side = max(w, h) * (1 + margin)
    half = side / 2

    H, W = img.shape[:2]
    nx1, ny1 = int(max(0, cx - half)), int(max(0, cy - half))
    nx2, ny2 = int(min(W, cx + half)), int(min(H, cy + half))

    crop = img[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return None
    pil_crop = Image.fromarray(crop).resize((target_size, target_size), Image.LANCZOS)
    return pil_crop


def face_brightness(image_path_or_array, bbox) -> float:
    img = image_path_or_array
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
    elif isinstance(img, Image.Image):
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean())


def get_skin_lab(image_path_or_array, bbox):
    """Mean CIE-Lab color of a small patch on the forehead/upper-cheek --
    picked to avoid eyes, eyebrows, and mouth, which have their own color
    statistics unrelated to skin tone. Used to catch skin-tone drift
    directly via measured color, rather than relying on a discrete
    auto-classifier (which would be both less reliable and more fraught
    than a direct pixel-color comparison for something like this)."""
    img = image_path_or_array
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
    elif isinstance(img, Image.Image):
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    # Central forehead band: roughly 30%-70% of face width, 12%-28% down
    # from the top of the bbox -- above the eyebrows, below the hairline.
    px1 = x1 + int(0.30 * w)
    px2 = x1 + int(0.70 * w)
    py1 = y1 + int(0.12 * h)
    py2 = y1 + int(0.28 * h)
    patch = img[py1:py2, px1:px2]
    if patch.size == 0:
        return None
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float64)
    return lab.reshape(-1, 3).mean(axis=0)  # (L, a, b)


def skin_tone_delta_e(lab1, lab2) -> float:
    """Simple CIE76 Euclidean distance in Lab space -- adequate for a
    pass/fail gate, no need for the full CIEDE2000 formula here."""
    if lab1 is None or lab2 is None:
        return 0.0
    return float(np.linalg.norm(np.array(lab1) - np.array(lab2)))


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def load_ip_model(device: str):
    # Author's pattern downloads the checkpoint to a local path rather than
    # letting diffusers fetch it -- IPAdapterFaceIDPlus expects a local file.
    ip_ckpt = hf_hub_download(repo_id=IP_ADAPTER_REPO, filename=IP_ADAPTER_WEIGHT)

    noise_scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        scheduler=noise_scheduler,
        feature_extractor=None,
        safety_checker=None,
    ).to(device)

    ip_model = IPAdapterFaceIDPlus(pipe, IMAGE_ENCODER, ip_ckpt, device)
    return ip_model


def generate(seed_path: str, out_dir: str, n: int, label: str, hair_desc: str = "",
             seed_value: int = 0, gender_override: str = None, skin_tone_desc: str = ""):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU detected -- this will be extremely slow. Use Colab/CUDA.")

    face_app = get_face_app()
    seed_embedding, seed_bbox, seed_gender = get_face_attrs(face_app, seed_path)
    if seed_embedding is None:
        raise SystemExit(f"No face detected in seed image {seed_path} -- use a clearer, front-facing photo.")

    seed_face_crop = get_face_crop(seed_path, seed_bbox)
    if seed_face_crop is None:
        raise SystemExit(f"Could not extract a face crop from {seed_path}.")

    seed_skin_lab = get_skin_lab(seed_path, seed_bbox)
    if seed_skin_lab is None:
        print("WARNING: could not sample skin tone from seed photo -- skin-tone gate disabled.")
    if not skin_tone_desc:
        print("NOTE: no --skin_tone_desc given. The base checkpoint has a known bias toward "
              "lighter skin under weak conditioning -- passing an explicit description "
              "(e.g. \"dark brown skin\", \"deep brown skin tone\") is strongly recommended "
              "and works the same way the gender anchor does below.")

    if gender_override:
        gender_word = gender_override
        seed_gender = 1 if gender_override == "man" else 0
    else:
        gender_word = GENDER_WORD.get(seed_gender)
        if gender_word is None:
            print("WARNING: could not detect gender attribute from seed photo -- "
                  "gender will not be anchored in the prompt or gated at accept-time. "
                  "Consider passing --gender_override man/woman.")

    faceid_embeds = torch.from_numpy(seed_embedding).unsqueeze(0)  # (1, 512)

    ip_model = load_ip_model(device)

    rng = random.Random(seed_value)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = out / f"{label}_manifest.csv"
    manifest = open(manifest_path, "w", newline="")
    writer = csv.writer(manifest)
    writer.writerow(["filename", "prompt", "similarity", "face_brightness", "guidance", "s_scale",
                      "adapter_scale", "gender_ok", "skin_tone_delta_e", "skin_tone_ok"])

    def run_once(prompt, guidance, s_scale, adapter_scale):
        seed_int = rng.randint(0, 2**31)
        images = ip_model.generate(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            face_image=seed_face_crop,
            faceid_embeds=faceid_embeds,
            shortcut=True,          # PlusV2 recommended setting
            scale=adapter_scale,    # cross-attention adapter weight -- see comment above
            s_scale=s_scale,
            num_samples=1,
            width=512,
            height=512,
            num_inference_steps=30,
            guidance_scale=guidance,
            seed=seed_int,
        )
        image = images[0]
        embedding, bbox, gender = get_face_attrs(face_app, image)
        sim = cosine_sim(seed_embedding, embedding) if embedding is not None else -1.0
        brightness = face_brightness(image, bbox) if bbox is not None else 0.0
        gender_ok = (seed_gender is None) or (gender is None) or (gender == seed_gender)
        gen_skin_lab = get_skin_lab(image, bbox) if bbox is not None else None
        skin_delta = skin_tone_delta_e(seed_skin_lab, gen_skin_lab)
        skin_tone_ok = (seed_skin_lab is None) or (gen_skin_lab is None) or (skin_delta <= SKIN_TONE_DELTA_E_THRESHOLD)
        return image, sim, brightness, gender_ok, skin_delta, skin_tone_ok

    generated = 0
    rejected = 0
    while generated < n:
        base_prompt = rng.choice(LIGHTING_PROMPTS)
        pose = rng.choice(POSE_PROMPTS)
        gaze = rng.choice(GAZE_PROMPTS)
        scale_desc = rng.choice(SCALE_PROMPTS)
        background = rng.choice(BACKGROUND_PROMPTS)
        expression = rng.choice(EXPRESSION_PROMPTS)
        parts = [base_prompt, pose, gaze, scale_desc, background, expression]
        # Both anchors go at the front, before lighting/pose/etc -- earlier
        # tokens carry more weight in SD1.5's text conditioning, and this
        # is exactly the mechanism that fixed gender drift, so it's applied
        # the same way here for skin tone.
        if skin_tone_desc:
            parts.insert(0, skin_tone_desc)
        if gender_word:
            parts.insert(0, f"photo of a {gender_word}")
        if hair_desc:
            parts.append(hair_desc)
        prompt = ", ".join(parts)

        guidance = rng.uniform(*GUIDANCE_RANGE)
        s_scale = S_SCALE
        adapter_scale = ADAPTER_SCALE

        result, sim, brightness, gender_ok, skin_delta, skin_tone_ok = run_once(
            prompt, guidance, s_scale, adapter_scale)

        accepted = False
        for _ in range(MAX_RETRIES_PER_IMAGE):
            if (sim >= SIMILARITY_THRESHOLD and brightness >= MIN_FACE_BRIGHTNESS
                    and gender_ok and skin_tone_ok):
                accepted = True
                break
            rejected += 1
            if brightness < MIN_FACE_BRIGHTNESS:
                guidance = min(9.0, guidance + 0.5)
            if sim < SIMILARITY_THRESHOLD or not gender_ok or not skin_tone_ok:
                # Escalate identity strength on failure only -- this trades
                # away some of this image's pose/lighting freedom for
                # fidelity, but only for the images that actually need it,
                # instead of capping everyone's diversity up front. The
                # CLIP image branch (s_scale) carries color/appearance
                # info from the face crop, so escalating it also pulls
                # skin tone back toward the reference, same as it does
                # for identity generally.
                s_scale = min(1.5, s_scale + 0.1)
                adapter_scale = min(1.0, adapter_scale + 0.1)
            result, sim, brightness, gender_ok, skin_delta, skin_tone_ok = run_once(
                prompt, guidance, s_scale, adapter_scale)

        if not accepted:
            print(f"  [low quality sim={sim:.2f} brightness={brightness:.0f} gender_ok={gender_ok} "
                  f"skin_tone_ok={skin_tone_ok}(dE={skin_delta:.1f})] "
                  f"kept after {MAX_RETRIES_PER_IMAGE} retries -- review manually, "
                  f"consider discarding if gender_ok or skin_tone_ok is False")

        fname = f"{label}_gen_{generated:04d}.png"
        result.save(out / fname)
        writer.writerow([fname, prompt, round(sim, 3), round(brightness, 1), round(guidance, 2),
                          round(s_scale, 2), round(adapter_scale, 2), gender_ok,
                          round(skin_delta, 1), skin_tone_ok])
        generated += 1
        if generated % 25 == 0:
            print(f"{generated}/{n} generated ({rejected} rejected+retried so far)")

    manifest.close()
    print(f"Done. {generated} images written to {out}. Manifest: {manifest_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, help="path to the single seed face image")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n", type=int, default=520, help="number of variations to generate")
    ap.add_argument("--label", required=True, help="e.g. classA or classB (used in filenames)")
    ap.add_argument("--hair_desc", default="",
                     help='Short description of the seed photo\'s hairstyle, e.g. '
                          '"short black twisted dreadlocks". FaceID conditioning does '
                          'NOT constrain hair -- describe it here or expect drift.')
    ap.add_argument("--seed_value", type=int, default=0)
    ap.add_argument("--gender_override", choices=["man", "woman"], default=None,
                     help="Force the gender anchor/gate instead of relying on insightface's "
                          "genderage detection (useful if it misreads the seed photo).")
    ap.add_argument("--skin_tone_desc", default="",
                     help='Short description of the seed photo\'s skin tone, e.g. '
                          '"dark brown skin" or "deep brown skin tone". Strongly recommended -- '
                          "the base checkpoint skews toward lighter skin under weak conditioning, "
                          "and this is the main lever to counter it, same mechanism as "
                          "--gender_override above. Also feeds a measured color-distance gate "
                          "that flags generations whose skin tone drifted from the seed.")
    args = ap.parse_args()
    generate(args.seed, args.out, args.n, args.label, args.hair_desc, args.seed_value,
              args.gender_override, args.skin_tone_desc)


# python part1_variations.py --seed ex_images/sandeep.jpg --out classB_gen_sandeep --n 300 --label classA --skin_tone_desc "dark brown skin"