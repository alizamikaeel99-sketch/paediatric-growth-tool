import streamlit as st
import cv2
import numpy as np
import os
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import plotly.graph_objects as go

st.set_page_config(page_title="Pediatric Growth Tool", layout="wide")

# ── BONE REGIONS ──────────────────────────────────────
BONE_REGIONS = {
    "radius": (0.30, 0.75, 0.55, 0.95),
    "ulna":   (0.55, 0.75, 0.80, 0.95),
    "mc1":    (0.65, 0.45, 0.85, 0.62),
    "mc3":    (0.38, 0.40, 0.58, 0.58),
    "mc5":    (0.10, 0.42, 0.32, 0.60),
    "pp1":    (0.65, 0.28, 0.82, 0.44),
    "pp3":    (0.38, 0.22, 0.57, 0.38),
    "pp5":    (0.08, 0.25, 0.28, 0.40),
    "mp3":    (0.38, 0.12, 0.56, 0.22),
    "mp5":    (0.08, 0.13, 0.27, 0.24),
    "dp1":    (0.65, 0.14, 0.82, 0.26),
    "dp3":    (0.38, 0.02, 0.56, 0.12),
    "dp5":    (0.15, 0.08, 0.32, 0.20),
}

# ── TW2 SCORES ────────────────────────────────────────
TW2_SCORES_MALE = {
    "radius": {1:15,2:17,3:21,4:27,5:48,6:77,7:96,8:106},
    "ulna":   {1:22,2:26,3:30,4:39,5:56,6:73,7:84,8:84},
    "mc1":    {1:4,2:5,3:11,4:19,5:24,6:28,7:30,8:32},
    "mc3":    {1:3,2:4,3:6,4:10,5:16,6:22,7:23,8:25},
    "mc5":    {1:3,2:3,3:6,4:12,5:17,6:21,7:23,8:25},
    "pp1":    {1:4,2:5,3:8,4:15,5:23,6:28,7:30,8:32},
    "pp3":    {1:3,2:4,3:6,4:13,5:20,6:23,7:24,8:26},
    "pp5":    {1:3,2:3,3:6,4:13,5:19,6:22,7:23,8:25},
    "mp3":    {1:3,2:4,3:7,4:13,5:19,6:22,7:23,8:25},
    "mp5":    {1:4,2:4,3:8,4:14,5:19,6:21,7:22,8:23},
    "dp1":    {1:4,2:4,3:7,4:14,5:23,6:30,7:31,8:33},
    "dp3":    {1:3,2:4,3:6,4:10,5:16,6:21,7:22,8:24},
    "dp5":    {1:3,2:4,3:7,4:11,5:16,6:20,7:21,8:23},
}
TW2_SCORES_FEMALE = {
    "radius": {1:16,2:19,3:24,4:33,5:57,6:83,7:100,8:108},
    "ulna":   {1:24,2:29,3:36,4:48,5:65,6:79,7:87,8:87},
    "mc1":    {1:5,2:6,3:12,4:20,5:26,6:30,7:32,8:33},
    "mc3":    {1:3,2:4,3:7,4:11,5:17,6:23,7:24,8:26},
    "mc5":    {1:3,2:4,3:7,4:13,5:18,6:22,7:24,8:26},
    "pp1":    {1:4,2:6,3:9,4:17,5:25,6:30,7:32,8:33},
    "pp3":    {1:3,2:4,3:7,4:14,5:21,6:24,7:25,8:27},
    "pp5":    {1:3,2:4,3:7,4:14,5:20,6:23,7:24,8:26},
    "mp3":    {1:3,2:5,3:8,4:14,5:20,6:23,7:24,8:26},
    "mp5":    {1:4,2:5,3:9,4:15,5:20,6:22,7:23,8:24},
    "dp1":    {1:4,2:5,3:8,4:16,5:25,6:32,7:33,8:35},
    "dp3":    {1:3,2:4,3:7,4:11,5:17,6:22,7:23,8:25},
    "dp5":    {1:3,2:4,3:8,4:12,5:17,6:21,7:22,8:24},
}
TW2_SMS_TO_AGE_MALE = {
    0:0.0,20:1.0,40:2.0,60:3.0,80:4.0,100:5.0,
    120:6.0,140:7.0,160:8.0,180:9.0,200:9.5,
    220:10.0,240:10.5,260:11.0,280:11.5,300:12.0,
    320:12.5,340:13.0,360:13.5,380:14.0,400:14.5,
    420:15.0,440:15.5,460:16.0,480:16.5,500:17.0,
    520:17.5,540:18.0,560:18.5,580:19.0,600:19.5,
}
TW2_SMS_TO_AGE_FEMALE = {
    0:0.0,20:1.0,40:2.0,60:3.0,80:4.0,100:5.0,
    120:6.0,140:7.0,160:8.0,180:9.0,200:9.5,
    220:10.0,240:10.5,260:11.0,280:11.5,300:12.0,
    320:12.5,340:13.0,360:13.5,380:14.0,400:14.5,
    420:15.0,440:15.5,460:16.0,480:16.5,500:17.0,
}

def sms_to_bone_age(sms, is_female):
    table = TW2_SMS_TO_AGE_FEMALE if is_female else TW2_SMS_TO_AGE_MALE
    keys = sorted(table.keys())
    closest = min(keys, key=lambda k: abs(k-sms))
    return table[closest]

# ── BP ────────────────────────────────────────────────
BP_MALE = {6.0:65.2,6.5:66.7,7.0:68.0,7.5:69.4,8.0:70.8,8.5:72.0,9.0:73.4,9.5:74.6,10.0:75.9,10.5:77.0,11.0:78.1,11.5:79.3,12.0:81.8,12.5:83.8,13.0:87.3,13.5:90.7,14.0:93.7,14.5:95.7,15.0:97.0,15.5:97.8,16.0:98.4,16.5:99.0,17.0:99.4,17.5:99.7,18.0:100.0}
BP_FEMALE = {6.0:71.4,6.5:72.8,7.0:74.3,7.5:75.8,8.0:77.3,8.5:78.8,9.0:80.3,9.5:81.8,10.0:83.3,10.5:84.8,11.0:86.3,11.5:88.2,12.0:90.1,12.5:92.0,13.0:93.9,13.5:95.4,14.0:96.9,14.5:97.8,15.0:98.4,15.5:98.9,16.0:99.3,16.5:99.6,17.0:99.8,17.5:100.0}

def bp_predict(bone_age_years, current_height_cm, is_female):
    table = BP_FEMALE if is_female else BP_MALE
    keys = sorted(table.keys())
    closest = min(keys, key=lambda k: abs(k-bone_age_years))
    percentage = table[closest]
    return (current_height_cm/percentage)*100, percentage

# ── RWT ───────────────────────────────────────────────
RWT_MALE = {
    (1,0):(0.966,0.199,0.606,-0.673,1.632),(2,0):(1.163,-0.186,0.523,0.104,-9.764),
    (3,0):(1.227,-0.413,0.475,0.388,-15.139),(4,0):(1.221,-0.523,0.444,0.405,-16.201),
    (5,0):(1.188,-0.551,0.418,0.303,-14.990),(6,0):(1.152,-0.524,0.394,0.161,-13.267),
    (7,0):(1.120,-0.468,0.373,0.006,-12.107),(8,0):(1.093,-0.400,0.358,-0.167,-11.701),
    (9,0):(1.063,-0.333,0.353,-0.389,-11.349),(10,0):(1.021,-0.279,0.360,-0.690,-9.671),
    (11,0):(0.960,-0.231,0.378,-1.094,-5.010),(12,0):(0.881,-0.198,0.403,-1.597,3.958),
    (13,0):(0.794,-0.170,0.421,-2.156,17.405),(14,0):(0.724,-0.136,0.412,-2.668,33.345),
    (15,0):(0.717,-0.081,0.342,-2.962,46.403),(16,0):(0.839,0.014,0.167,-2.776,46.391),
}
RWT_FEMALE = {
    (1,0):(1.087,-0.271,0.386,0.434,21.729),(2,0):(1.170,-0.594,0.316,-0.523,19.131),
    (3,0):(1.210,-0.757,0.262,-0.736,18.474),(4,0):(1.215,-0.800,0.224,-0.655,17.855),
    (5,0):(1.190,-0.761,0.200,-0.571,17.398),(6,0):(1.140,-0.671,0.190,-0.647,18.229),
    (7,0):(1.069,-0.557,0.189,-0.938,21.642),(8,0):(0.983,-0.439,0.196,-1.418,28.448),
    (9,0):(0.891,-0.334,0.207,-2.003,38.520),(10,0):(0.803,-0.250,0.216,-2.581,50.525),
    (11,0):(0.736,-0.190,0.216,-3.029,61.841),(12,0):(0.710,-0.151,0.201,-3.245,68.670),
    (13,0):(0.752,-0.121,0.160,-3.166,66.339),(14,0):(0.898,-0.083,0.083,-2.800,49.781),
}

def rwt_predict(chron_years, chron_months, height, weight, midparent, bone_age_decimal, is_female):
    table = RWT_FEMALE if is_female else RWT_MALE
    key = (chron_years, chron_months)
    if key not in table:
        all_keys = list(table.keys())
        key = min(all_keys, key=lambda k: abs(k[0]*12+k[1]-(chron_years*12+chron_months)))
    b_adt,b_peso,b_amp,b_id,b0 = table[key]
    return b_adt*height + b_peso*weight + b_amp*midparent + b_id*bone_age_decimal + b0

# ── GROWTH CHARTS ─────────────────────────────────────
# WHO Height-for-age (cm) — ages 2-19
WHO_MALE = {
    "ages": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19],
    "p3":  [82.5,89.1,94.9,100.3,105.3,110.0,114.6,119.2,123.9,128.6,133.4,138.5,144.0,149.4,154.4,158.2,160.6,161.9],
    "p10": [84.4,91.2,97.2,102.7,107.8,112.5,117.2,121.9,126.7,131.6,136.6,141.9,147.4,152.7,157.4,161.1,163.4,164.6],
    "p25": [86.4,93.4,99.5,105.1,110.3,115.2,119.9,124.7,129.6,134.5,139.7,145.1,150.7,155.9,160.5,164.0,166.2,167.3],
    "p50": [88.8,96.1,102.3,108.0,113.3,118.3,123.2,128.1,133.0,138.1,143.4,148.9,154.5,159.6,163.9,167.2,169.2,170.1],
    "p75": [91.2,98.8,105.2,111.0,116.4,121.5,126.4,131.4,136.5,141.7,147.2,152.8,158.3,163.2,167.3,170.4,172.2,172.9],
    "p90": [93.3,101.1,107.6,113.5,119.0,124.2,129.2,134.3,139.5,144.8,150.3,156.0,161.5,166.2,170.0,172.9,174.6,175.1],
    "p97": [95.5,103.6,110.3,116.3,121.9,127.2,132.3,137.5,142.8,148.3,153.8,159.6,165.1,169.6,173.2,175.9,177.4,177.8],
}
WHO_FEMALE = {
    "ages": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19],
    "p3":  [81.0,87.4,93.0,98.2,103.0,107.6,112.0,116.3,120.7,125.2,130.0,134.5,138.2,140.8,142.4,143.3,143.8,144.1],
    "p10": [83.0,89.6,95.3,100.6,105.5,110.2,114.7,119.1,123.6,128.2,133.1,137.6,141.3,143.8,145.4,146.2,146.7,147.0],
    "p25": [85.1,91.9,97.8,103.2,108.2,112.9,117.5,122.0,126.6,131.4,136.3,140.8,144.4,146.9,148.4,149.2,149.7,149.9],
    "p50": [87.6,94.7,100.7,106.2,111.3,116.2,120.9,125.5,130.2,135.1,140.0,144.5,148.0,150.4,151.8,152.5,152.9,153.1],
    "p75": [90.2,97.6,103.7,109.3,114.5,119.5,124.3,129.0,133.8,138.7,143.6,148.0,151.5,153.8,155.2,155.9,156.2,156.4],
    "p90": [92.5,100.1,106.4,112.1,117.4,122.5,127.4,132.2,137.1,142.1,146.9,151.3,154.7,156.9,158.2,158.8,159.1,159.3],
    "p97": [94.9,102.8,109.3,115.1,120.5,125.7,130.7,135.6,140.6,145.7,150.5,154.8,158.0,160.1,161.3,161.8,162.1,162.2],
}

CDC_MALE = {
    "ages": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "p3":  [82.6,89.0,94.9,100.5,105.8,110.7,115.3,119.7,124.1,128.7,133.5,138.7,144.3,149.7,154.4,158.0,160.5,161.8,162.3],
    "p10": [84.9,91.5,97.5,103.1,108.5,113.4,118.1,122.6,127.1,131.8,136.8,142.2,147.8,153.1,157.5,160.9,163.1,164.2,164.6],
    "p25": [87.0,93.8,99.9,105.6,111.0,116.0,120.8,125.4,130.0,134.8,139.9,145.5,151.1,156.2,160.4,163.6,165.6,166.6,166.9],
    "p50": [89.5,96.5,102.7,108.6,114.1,119.2,124.1,128.8,133.6,138.5,143.7,149.5,155.2,160.2,164.1,167.0,168.8,169.7,169.9],
    "p75": [92.1,99.3,105.6,111.6,117.2,122.4,127.4,132.2,137.1,142.2,147.6,153.4,159.0,163.8,167.5,170.2,171.8,172.5,172.7],
    "p90": [94.3,101.8,108.3,114.3,120.0,125.3,130.4,135.4,140.4,145.6,151.0,156.8,162.4,167.0,170.5,173.0,174.4,175.0,175.1],
    "p97": [96.7,104.4,111.1,117.3,123.1,128.5,133.7,138.8,143.9,149.3,154.9,160.7,166.2,170.6,173.9,176.1,177.4,177.8,177.9],
}
CDC_FEMALE = {
    "ages": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "p3":  [80.9,87.2,92.9,98.2,103.1,107.8,112.2,116.4,120.8,125.5,130.3,134.5,137.8,140.0,141.4,142.1,142.5,142.7,142.8],
    "p10": [83.2,89.7,95.6,101.0,106.0,110.8,115.4,119.7,124.2,129.1,134.0,138.2,141.4,143.5,144.8,145.4,145.8,145.9,146.0],
    "p25": [85.5,92.2,98.2,103.7,108.8,113.7,118.4,122.8,127.4,132.4,137.3,141.4,144.6,146.6,147.8,148.4,148.7,148.9,148.9],
    "p50": [88.3,95.2,101.3,106.9,112.1,117.1,121.9,126.4,131.1,136.2,141.1,145.1,148.2,150.1,151.2,151.8,152.0,152.2,152.2],
    "p75": [91.1,98.2,104.5,110.2,115.5,120.6,125.5,130.1,134.9,140.0,144.8,148.8,151.8,153.7,154.7,155.2,155.4,155.5,155.6],
    "p90": [93.5,100.9,107.4,113.2,118.6,123.8,128.8,133.5,138.4,143.5,148.2,152.2,155.1,157.0,157.9,158.4,158.6,158.7,158.7],
    "p97": [96.0,103.7,110.5,116.4,121.9,127.3,132.4,137.2,142.2,147.4,152.0,155.9,158.7,160.5,161.4,161.9,162.1,162.1,162.2],
}

def plot_growth_chart(standard, is_female, current_age, current_height, predicted_height):
    if standard == "WHO":
        data = WHO_FEMALE if is_female else WHO_MALE
    else:
        data = CDC_FEMALE if is_female else CDC_MALE

    ages = data["ages"]
    sex_label = "Girls" if is_female else "Boys"
    title = f"{standard} Height-for-Age — {sex_label}"

    fig = go.Figure()

    percentiles = [
        ("p3",  "3rd",  "rgba(200,200,200,0.3)", "#aaaaaa"),
        ("p10", "10th", "rgba(150,200,255,0.3)", "#6699cc"),
        ("p25", "25th", "rgba(100,180,255,0.3)", "#3377bb"),
        ("p50", "50th", "rgba(50,150,255,0.5)",  "#0055aa"),
        ("p75", "75th", "rgba(100,180,255,0.3)", "#3377bb"),
        ("p90", "90th", "rgba(150,200,255,0.3)", "#6699cc"),
        ("p97", "97th", "rgba(200,200,200,0.3)", "#aaaaaa"),
    ]

    for key, label, fill, color in percentiles:
        fig.add_trace(go.Scatter(
            x=ages, y=data[key],
            mode="lines",
            name=label,
            line=dict(color=color, width=1.5),
            hovertemplate=f"{label} percentile: %{{y:.1f}} cm<extra></extra>"
        ))

    # Current height point
    fig.add_trace(go.Scatter(
        x=[current_age], y=[current_height],
        mode="markers",
        name="Current Height",
        marker=dict(color="red", size=12, symbol="circle"),
        hovertemplate=f"Age: {current_age:.1f}y<br>Height: {current_height} cm<extra></extra>"
    ))

    # Predicted adult height line
    fig.add_hline(
        y=predicted_height,
        line_dash="dash",
        line_color="green",
        annotation_text=f"Predicted: {predicted_height:.1f} cm",
        annotation_position="right"
    )

    fig.add_trace(go.Scatter(
        x=[20], y=[predicted_height],
        mode="markers",
        name="Predicted Height",
        marker=dict(color="green", size=12, symbol="star"),
        hovertemplate=f"Predicted adult height: {predicted_height:.1f} cm<extra></extra>"
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Age (years)",
        yaxis_title="Height (cm)",
        yaxis=dict(range=[70, 200]),
        xaxis=dict(range=[2, 20]),
        height=500,
        legend=dict(orientation="v", x=1.02),
        hovermode="x unified"
    )

    return fig

# ── LOAD MODELS ───────────────────────────────────────
@st.cache_resource
def load_gp_model():
    from transformers import AutoModel
    model = AutoModel.from_pretrained("ianpan/bone-age", trust_remote_code=True)
    return model.eval()

@st.cache_resource
def load_tw2_model():
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    fe = nn.Sequential(*list(resnet.children())[:-1])
    fe.eval()
    return fe

@st.cache_resource
def load_ref_db():
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    fe = load_tw2_model()
    def get_feat(path):
        img = Image.open(path).convert("L")
        t = transform(img).unsqueeze(0)
        with torch.no_grad():
            return fe(t).squeeze().numpy()
    db = {}
    for bone in BONE_REGIONS:
        db[bone] = {}
        for stage in range(1,9):
            feats = []
            for n in range(1,4):
                p = f"tw_reference_images/{bone}/stage{stage}_{n}.jpg"
                if os.path.exists(p):
                    try: feats.append(get_feat(p))
                    except: pass
            if feats:
                db[bone][stage] = feats
    return db

def get_features(img_arr, fe):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.fromarray(cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY))
    t = transform(img).unsqueeze(0)
    with torch.no_grad():
        return fe(t).squeeze().numpy()

def cosine_sim(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)

def match_stage(crop, bone_name, ref_db, fe):
    q = get_features(crop, fe)
    best_stage, best_sim = 1, -1
    for stage, refs in ref_db[bone_name].items():
        for r in refs:
            s = cosine_sim(q, r)
            if s > best_sim:
                best_sim = s
                best_stage = stage
    return best_stage, best_sim

def crop_bone(img, bone_name):
    h, w = img.shape[:2]
    x1p,y1p,x2p,y2p = BONE_REGIONS[bone_name]
    return img[int(y1p*h):int(y2p*h), int(x1p*w):int(x2p*w)]

# ── UI ────────────────────────────────────────────────
st.title("🦴 Pediatric Growth Tool")
st.markdown("AI-powered bone age assessment and adult height prediction.")
st.markdown("---")

st.markdown("## 1️⃣ Patient Information")
c1, c2, c3 = st.columns(3)
with c1:
    sex = st.radio("Sex", ["Male","Female"], horizontal=True)
    is_female = sex == "Female"
    chron_years  = st.number_input("Age (years)", 1, 18, 10)
    chron_months = st.number_input("Age (months)", 0, 11, 0)
with c2:
    height = st.number_input("Current Height (cm)", 50.0, 220.0, 140.0)
    weight = st.number_input("Current Weight (kg)", 5.0, 150.0, 35.0)
with c3:
    father_h = st.number_input("Father Height (cm)", 140.0, 220.0, 175.0)
    mother_h = st.number_input("Mother Height (cm)", 130.0, 200.0, 162.0)
    chart_standard = st.radio("Growth Chart Standard", ["WHO","CDC"], horizontal=True)

midparent = (father_h + mother_h) / 2
current_age_decimal = chron_years + chron_months/12

st.markdown("---")
st.markdown("## 2️⃣ Upload Hand X-ray")
uploaded = st.file_uploader("Upload Hand X-ray (JPG or PNG)", type=["jpg","jpeg","png"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded X-ray", width=400)

    st.markdown("---")
    if st.button("🚀 Run Full Analysis", type="primary"):

        st.markdown("## 3️⃣ Results")

        # GP BONE AGE
        with st.spinner("Running GP bone age..."):
            try:
                gp_model = load_gp_model()
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                x = gp_model.preprocess(img_gray)
                x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).float()
                female_tensor = torch.tensor([1 if is_female else 0])
                with torch.inference_mode():
                    gp_months = gp_model(x, female_tensor).item()
                gp_age = gp_months / 12
                gp_ok = True
            except:
                gp_age = None
                gp_ok = False

        # TW2 BONE AGE
        with st.spinner("Running TW2 bone staging..."):
            fe = load_tw2_model()
            ref_db = load_ref_db()
            scores_table = TW2_SCORES_FEMALE if is_female else TW2_SCORES_MALE
            stage_letters = {1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',7:'H',8:'I'}
            results = []
            for bone in BONE_REGIONS.keys():
                crop = crop_bone(img, bone)
                if crop.size == 0:
                    continue
                stage, sim = match_stage(crop, bone, ref_db, fe)
                score = scores_table[bone].get(stage, 0)
                results.append((bone, stage, score, sim, crop))
            total_sms = sum(r[2] for r in results)
            tw2_age = sms_to_bone_age(total_sms, is_female)

        # BONE AGE RESULTS
        st.markdown("### 🦴 Bone Age")
        ca, cb, cc = st.columns(3)
        with ca:
            st.metric("GP Bone Age (ianpan)", f"{gp_age:.1f} years" if gp_ok else "Error")
        with cb:
            st.metric("TW2 Bone Age", f"{tw2_age:.1f} years")
        with cc:
            if gp_ok:
                avg_bone = (gp_age + tw2_age) / 2
                st.metric("Average Bone Age", f"{avg_bone:.1f} years")
                bone_age_for_height = avg_bone
            else:
                bone_age_for_height = tw2_age
                st.metric("Bone Age Used", f"{tw2_age:.1f} years")

        # HEIGHT PREDICTION
        st.markdown("### 📏 Height Prediction")
        bp_pred, bp_pct = bp_predict(bone_age_for_height, height, is_female)
        rwt_pred = rwt_predict(chron_years, chron_months, height, weight,
                               midparent, bone_age_for_height, is_female)
        avg_pred = (bp_pred + rwt_pred) / 2

        ha, hb, hc = st.columns(3)
        with ha: st.metric("BP Prediction", f"{bp_pred:.1f} cm")
        with hb: st.metric("RWT Prediction", f"{rwt_pred:.1f} cm")
        with hc: st.metric("🎯 Final Prediction", f"{avg_pred:.1f} cm")

        # GROWTH CHART
        st.markdown("### 📈 Growth Chart")
        tab_who, tab_cdc = st.tabs(["WHO Chart", "CDC Chart"])
        with tab_who:
            fig_who = plot_growth_chart("WHO", is_female, current_age_decimal, height, avg_pred)
            st.plotly_chart(fig_who, use_container_width=True)
        with tab_cdc:
            fig_cdc = plot_growth_chart("CDC", is_female, current_age_decimal, height, avg_pred)
            st.plotly_chart(fig_cdc, use_container_width=True)

        # TW2 DETAILS
        with st.expander("📊 TW2 Bone Stage Details"):
            cols = st.columns(4)
            for i, (bone, stage, score, sim, crop) in enumerate(results):
                with cols[i % 4]:
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    st.image(crop_rgb, caption=f"{bone.upper()}", width=150)
                    st.markdown(f"**Stage {stage_letters[stage]}** | {score}pts")
                    conf = "🟢" if sim>0.5 else "🟡" if sim>0.35 else "🔴"
                    st.markdown(f"{conf} {sim:.2f}")

        # FULL REPORT
        with st.expander("📋 Full Report"):
            st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| Sex | {sex} |
| Chronological Age | {chron_years}y {chron_months}m |
| Current Height | {height} cm |
| Current Weight | {weight} kg |
| Midparent Height | {midparent:.1f} cm |
| GP Bone Age | {f"{gp_age:.1f} years" if gp_ok else "Error"} |
| TW2 Bone Age | {tw2_age:.1f} years |
| TW2 SMS Score | {total_sms} |
| Bone Age Used | {bone_age_for_height:.1f} years |
| BP Prediction | {bp_pred:.1f} cm |
| RWT Prediction | {rwt_pred:.1f} cm |
| **Final Prediction** | **{avg_pred:.1f} cm** |
            """)

        st.info("⚠️ Results should be reviewed by a qualified clinician.")
        