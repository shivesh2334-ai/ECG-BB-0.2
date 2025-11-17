import streamlit as st
import anthropic
import base64
import json
from PIL import Image
import io

# Page configuration
st.set_page_config(
    page_title="ECG Analysis System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #f8fafc;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #3b82f6;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .finding-positive {
        color: #dc2626;
        font-weight: bold;
    }
    .finding-negative {
        color: #16a34a;
    }
    .metric-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
    .info-box {
        background-color: #dbeafe;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
    }
    .warning-box {
        background-color: #fef3c7;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #f59e0b;
    }
    .success-box {
        background-color: #d1fae5;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #10b981;
    }
    .rhythm-box {
        background-color: #fce7f3;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ec4899;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None

def encode_image(image_file):
    """Convert uploaded file to base64"""
    bytes_data = image_file.getvalue()
    return base64.b64encode(bytes_data).decode('utf-8')

def analyze_ecg_with_claude(image_file, api_key):
    """Analyze ECG using Claude API with comprehensive rhythm analysis"""
    
    client = anthropic.Anthropic(api_key=api_key)
    
    # Determine file type and prepare content
    file_type = image_file.type
    base64_data = encode_image(image_file)
    
    analysis_prompt = """You are an expert cardiologist analyzing an ECG. Use the systematic approach to ECG interpretation.

CRITICAL: Analyze using standard ECG grid parameters:
- Horizontal: 0.04s (40ms) per small box, 0.20s (200ms) per large box at 25mm/s
- Vertical: 1mm = 0.1mV (standard calibration: 10mm = 1mV)
- Paper speed: 25mm/s (note if different)

Follow this SYSTEMATIC 8-STEP APPROACH:

STEP 1 - RATE:
- Calculate heart rate from RR intervals
- Normal: 60-100 bpm
- Bradycardia: <60 bpm
- Tachycardia: >100 bpm
- Method: 300/number of large boxes OR 60/RR interval in seconds

STEP 2 - RHYTHM ANALYSIS (MOST CRITICAL):
A. P Wave Analysis:
   - Are P waves present and visible in all leads?
   - P wave rate (PP interval)?
   - P wave morphology and axis:
     * Normal sinus: upright in I, II, aVF, V4-V6; negative in aVR
     * Abnormal morphology suggests ectopic rhythm
   - P wave duration (<0.12s normal) and amplitude (<0.25mV normal)
   
B. P Wave-QRS Relationship:
   - Is there 1:1 P:QRS relationship?
   - Do P waves precede QRS? What is PR interval (normal 0.12-0.20s)?
   - Are there retrograde P waves (after QRS)?
   - More P waves than QRS = AV block
   - More QRS than P waves = junctional or ventricular rhythm
   
C. QRS Regularity:
   - Regular or irregular?
   - If irregular: regularly irregular or irregularly irregular?
   - Irregularly irregular rhythms: sinus arrhythmia, atrial fibrillation, sinus with PACs, multifocal atrial rhythm/tachycardia, variable AV block

D. Rhythm Diagnosis:
   - Identify specific rhythm (sinus, atrial fib, flutter, junctional, ventricular, etc.)
   - Note any premature beats (PACs, PVCs)
   - Identify conduction blocks if present

STEP 3 - AXIS:
- Normal: -30° to +90°
- Left axis deviation: -30° to -90°
- Right axis deviation: +90° to +180°
- Extreme axis: -90° to -180°
- Method: Use leads I, II, aVF

STEP 4 - INTERVALS:
- PR interval: 0.12-0.20s (3-5 small boxes)
  * Short PR: <0.12s (WPW, enhanced AV conduction)
  * Long PR: >0.20s (1st degree AV block)
- QRS duration: 0.06-0.10s (1.5-2.5 small boxes)
  * Wide QRS: ≥0.12s (BBB, ventricular rhythm, pacing, pre-excitation)
- QT/QTc interval:
  * QTc = QT / √RR interval (Bazett's formula)
  * Normal QTc: ≤440ms (men), ≤460ms (women)
  * Note: QRS widening increases QT but not repolarization time

STEP 5 - P WAVE DETAILED:
- Morphology in each lead
- Atrial enlargement:
  * RAE: Tall peaked P in II (≥2.5mm), positive in V1
  * LAE: Notched P in II, biphasic in V1 with deep negative terminal deflection
- In AF: analyze f-wave characteristics

STEP 6 - QRS COMPLEX:
- Bundle branch blocks:
  * LBBB: QRS ≥120ms, broad R in I/aVL/V5-V6, no Q in I/V5-V6, deep S in V1-V3
  * RBBB: QRS ≥120ms, rsR' in V1, wide S in I/aVL/V5-V6
- Ventricular hypertrophy:
  * LVH: Sokolow-Lyon (S(V1) + R(V5/6) ≥35mm), Cornell criteria, strain pattern
  * RVH: RAD >110°, tall R in V1, deep S in V5-V6, RV strain
- Q waves: Pathologic if ≥0.04s wide or ≥25% of QRS height
- R wave progression V1-V6
- Pre-excitation (delta waves)

STEP 7 - ST-T WAVE:
- ST segment relative to TP segment (isoelectric baseline):
  * Elevation: height, distribution, morphology (concave vs convex)
  * Depression: depth, distribution, morphology (upsloping, horizontal, downsloping)
  * J point position
- T wave:
  * Concordance with QRS (normal)
  * Inversion: which leads, depth
  * Tall peaked T waves (hyperkalemia)
  * Flattened T waves
- U waves if present

STEP 8 - OVERALL INTERPRETATION:
- Synthesize all findings
- Primary rhythm diagnosis
- Conduction abnormalities
- Chamber enlargement
- Ischemia/infarction patterns
- Other abnormalities
- Clinical significance and urgency

Return results in JSON format with this EXACT structure:
{
  "step1_rate": {
    "heartRate": number,
    "rrInterval": number,
    "classification": "normal/bradycardia/tachycardia",
    "method": "calculation method used"
  },
  "step2_rhythm": {
    "pWaves": {
      "present": true/false,
      "morphology": "description",
      "axis": "description",
      "rate": number,
      "duration": number,
      "amplitude": number,
      "interpretation": "normal sinus/ectopic/absent"
    },
    "pQrsRelationship": {
      "ratio": "1:1 or other",
      "prInterval": number,
      "prConstant": true/false,
      "conduction": "description"
    },
    "qrsRegularity": "regular/regularly irregular/irregularly irregular",
    "rhythmDiagnosis": "specific rhythm name",
    "prematureBeats": "PACs/PVCs if present",
    "conductionBlock": "type if present or none"
  },
  "step3_axis": {
    "qrsAxis": number,
    "classification": "normal/LAD/RAD/extreme",
    "method": "description of determination",
    "causes": ["potential causes if abnormal"]
  },
  "step4_intervals": {
    "prInterval": number,
    "prInterpretation": "normal/short/prolonged",
    "qrsDuration": number,
    "qrsInterpretation": "normal/wide",
    "qtInterval": number,
    "qtcInterval": number,
    "qtcInterpretation": "normal/short/prolonged",
    "correctionFormula": "Bazett/Fridericia/etc"
  },
  "step5_pWaveDetailed": {
    "morphologyByLead": "detailed description",
    "atrialEnlargement": {
      "rae": true/false,
      "lae": true/false,
      "criteria": ["criteria met"]
    }
  },
  "step6_qrsComplex": {
    "bundleBranchBlock": {
      "lbbb": {
        "present": true/false,
        "criteria": ["criteria met"],
        "straussCriteria": true/false
      },
      "rbbb": {
        "present": true/false,
        "criteria": ["criteria met"]
      }
    },
    "ventricularHypertrophy": {
      "lvh": {
        "present": true/false,
        "sokolowLyon": number,
        "cornell": number,
        "criteria": ["criteria met"]
      },
      "rvh": {
        "present": true/false,
        "criteria": ["criteria met"]
      }
    },
    "qWaves": {
      "present": true/false,
      "location": "leads if present",
      "pathologic": true/false
    },
    "rWaveProgression": "normal/poor/early transition",
    "preexcitation": true/false
  },
  "step7_stTwave": {
    "stSegment": {
      "elevation": {
        "present": true/false,
        "leads": ["list of leads"],
        "magnitude": "description",
        "morphology": "concave/convex"
      },
      "depression": {
        "present": true/false,
        "leads": ["list of leads"],
        "magnitude": "description",
        "morphology": "upsloping/horizontal/downsloping"
      }
    },
    "tWave": {
      "concordance": "concordant/discordant",
      "inversion": {
        "present": true/false,
        "leads": ["list if present"]
      },
      "peaked": true/false,
      "flattened": true/false
    },
    "uWave": {
      "present": true/false,
      "description": "if present"
    }
  },
  "step8_overallInterpretation": {
    "primaryDiagnosis": "main ECG diagnosis",
    "secondaryFindings": ["list of additional findings"],
    "clinicalSignificance": "interpretation",
    "urgency": "emergent/urgent/routine",
    "recommendations": ["clinical recommendations"],
    "differentialDiagnosis": ["possible diagnoses to consider"]
  }
}

Be thorough and systematic. Include measurements in milliseconds and millimeters where applicable."""

    # Prepare message content based on file type
    if file_type == 'application/pdf':
        content = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": base64_data
                }
            },
            {"type": "text", "text": analysis_prompt}
        ]
    else:
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": file_type,
                    "data": base64_data
                }
            },
            {"type": "text", "text": analysis_prompt}
        ]
    
    # Call Claude API
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=8000,
        messages=[
            {
                "role": "user",
                "content": content
            }
        ]
    )
    
    # Extract response
    response_text = message.content[0].text
    
    # Try to extract JSON
    try:
        # Find JSON in response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx]
            return json.loads(json_str)
        else:
            return {"error": False, "rawAnalysis": response_text}
    except Exception as e:
        return {"error": False, "rawAnalysis": response_text}

def display_step_card(step_number, title, data, icon="📊"):
    """Display a systematic analysis step card"""
    st.markdown(f"### {icon} Step {step_number}: {title}")
    
    with st.container():
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, bool):
                    status = "✅ Yes" if value else "❌ No"
                    color_class = "finding-positive" if value else "finding-negative"
                    st.markdown(f"**{key.replace('_', ' ').title()}:** <span class='{color_class}'>{status}</span>", unsafe_allow_html=True)
                elif isinstance(value, list):
                    if value:  # Only show if list is not empty
                        st.markdown(f"**{key.replace('_', ' ').title()}:**")
                        for item in value:
                            st.markdown(f"  • {item}")
                elif isinstance(value, dict):
                    st.markdown(f"**{key.replace('_', ' ').title()}:**")
                    display_nested_dict(value, indent=1)
                elif isinstance(value, (int, float)):
                    st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
                elif value:  # Only show if not empty string
                    st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
        
        st.markdown('</div>', unsafe_allow_html=True)

def display_nested_dict(data, indent=0):
    """Display nested dictionary data"""
    indent_str = "  " * indent
    for key, value in data.items():
        if isinstance(value, bool):
            status = "✅ Yes" if value else "❌ No"
            st.markdown(f"{indent_str}• **{key.replace('_', ' ').title()}:** {status}")
        elif isinstance(value, list):
            if value:
                st.markdown(f"{indent_str}• **{key.replace('_', ' ').title()}:**")
                for item in value:
                    st.markdown(f"{indent_str}  - {item}")
        elif isinstance(value, dict):
            st.markdown(f"{indent_str}• **{key.replace('_', ' ').title()}:**")
            display_nested_dict(value, indent + 1)
        elif value is not None and value != "":
            st.markdown(f"{indent_str}• **{key.replace('_', ' ').title()}:** {value}")

# Header
st.markdown("""
<div class="main-header">
    <h1>🫀 ECG Analysis System</h1>
    <p>Systematic ECG Interpretation: Rate • Rhythm • Axis • Intervals • Waveforms</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("Anthropic API Key", type="password", help="Enter your Anthropic API key")
    
    st.markdown("---")
    
    st.markdown("""
    ### 📋 Systematic Analysis
    
    **8-Step Approach:**
    1. ⏱️ Rate (60-100 bpm)
    2. 💓 Rhythm (P waves, regularity)
    3. 📐 Axis (-30° to +90°)
    4. ⏲️ Intervals (PR, QRS, QT)
    5. 📊 P Wave Analysis
    6. 🫀 QRS Complex (BBB, hypertrophy)
    7. 📈 ST-T Wave Changes
    8. 🎯 Overall Interpretation
    
    **ECG Grid Standards:**
    - Horizontal: 0.04s/box
    - Vertical: 1mm = 0.1mV
    - Paper speed: 25 mm/s
    """)
    
    st.markdown("---")
    
    st.info("💡 Upload clear 12-lead ECG for comprehensive analysis")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload ECG")
    
    uploaded_file = st.file_uploader(
        "Choose an ECG file",
        type=['jpg', 'jpeg', 'png', 'pdf'],
        help="Upload 12-lead ECG in JPG, JPEG, PNG, or PDF format"
    )
    
    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file
        
        # Display preview for images
        if uploaded_file.type != 'application/pdf':
            st.subheader("📸 Preview")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        else:
            st.success(f"✅ PDF uploaded: {uploaded_file.name}")
    
    # Analyze button
    if st.session_state.uploaded_file is not None:
        if st.button("🔍 Analyze ECG", type="primary", use_container_width=True):
            if not api_key:
                st.error("⚠️ Please enter your Anthropic API key in the sidebar")
            else:
                with st.spinner("🔬 Performing systematic ECG analysis... This may take a moment..."):
                    try:
                        results = analyze_ecg_with_claude(st.session_state.uploaded_file, api_key)
                        st.session_state.analysis_results = results
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")

with col2:
    st.header("📊 Quick Summary")
    
    if st.session_state.analysis_results is None:
        st.info("👈 Upload an ECG and click 'Analyze ECG' to see results")
    else:
        results = st.session_state.analysis_results
        
        if results.get('error'):
            st.error(f"❌ {results.get('message', 'Analysis error occurred')}")
        else:
            # Success message
            st.markdown('<div class="success-box">✅ <strong>Systematic Analysis Complete</strong><br>8-step ECG interpretation performed</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Quick metrics
            metric_cols = st.columns(3)
            
            if 'step1_rate' in results and 'heartRate' in results['step1_rate']:
                with metric_cols[0]:
                    rate = results['step1_rate']['heartRate']
                    classification = results['step1_rate'].get('classification', 'N/A')
                    st.metric("Heart Rate", f"{rate} bpm", classification.upper())
            
            if 'step4_intervals' in results and 'qrsDuration' in results['step4_intervals']:
                with metric_cols[1]:
                    qrs = results['step4_intervals']['qrsDuration']
                    st.metric("QRS Duration", f"{qrs} ms")
            
            if 'step4_intervals' in results and 'qtcInterval' in results['step4_intervals']:
                with metric_cols[2]:
                    qtc = results['step4_intervals']['qtcInterval']
                    st.metric("QTc Interval", f"{qtc} ms")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Rhythm diagnosis highlight
            if 'step2_rhythm' in results and 'rhythmDiagnosis' in results['step2_rhythm']:
                rhythm = results['step2_rhythm']['rhythmDiagnosis']
                st.markdown(f'<div class="rhythm-box"><strong>💓 Rhythm Diagnosis:</strong><br><h3 style="margin:0; color:#ec4899;">{rhythm}</h3></div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
            
            # Overall interpretation preview
            if 'step8_overallInterpretation' in results:
                interp = results['step8_overallInterpretation']
                if 'primaryDiagnosis' in interp:
                    urgency = interp.get('urgency', 'routine').upper()
                    urgency_color = {
                        'EMERGENT': 'background-color: #fee2e2; border-left-color: #dc2626;',
                        'URGENT': 'background-color: #fef3c7; border-left-color: #f59e0b;',
                        'ROUTINE': 'background-color: #d1fae5; border-left-color: #10b981;'
                    }
                    style = urgency_color.get(urgency, urgency_color['ROUTINE'])
                    
                    st.markdown(f'<div style="padding:1rem; border-radius:8px; border-left:4px solid; {style}"><strong>🎯 Primary Diagnosis:</strong><br>{interp["primaryDiagnosis"]}<br><br><strong>⚠️ Urgency:</strong> {urgency}</div>', unsafe_allow_html=True)

# Display detailed systematic analysis
if st.session_state.analysis_results and not st.session_state.analysis_results.get('error'):
    results = st.session_state.analysis_results
    
    st.markdown("---")
    st.header("📋 Detailed Systematic Analysis")
    
    tabs = st.tabs([
        "1️⃣ Rate",
        "2️⃣ Rhythm", 
        "3️⃣ Axis",
        "4️⃣ Intervals",
        "5️⃣ P Wave",
        "6️⃣ QRS Complex",
        "7️⃣ ST-T Wave",
        "8️⃣ Interpretation"
    ])
    
    with tabs[0]:
        if 'step1_rate' in results:
            display_step_card(1, "Rate Analysis", results['step1_rate'], "⏱️")
    
    with tabs[1]:
        if 'step2_rhythm' in results:
            display_step_card(2, "Rhythm Analysis", results['step2_rhythm'], "💓")
            st.info("**Rhythm Analysis Key Points:**\n- P wave presence and morphology\n- P-QRS relationship\n- Regularity of rhythm\n- Specific rhythm diagnosis")
  
