"""Generate the CS320 Term Project Technical Report PDF using ReportLab."""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage


NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
ACCENT_BLUE = colors.HexColor("#2563EB")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")


def build_styles():
    styles = getSampleStyleSheet()
    s = {}
    s["Body"] = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.6,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
        textColor=colors.HexColor("#0F172A"),
    )
    s["Bullet"] = ParagraphStyle(
        "Bullet",
        parent=s["Body"],
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3.5,
    )
    s["H1"] = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True,
    )
    s["H2"] = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#1E40AF"),
        spaceBefore=7,
        spaceAfter=3.5,
        keepWithNext=True,
    )
    s["Caption"] = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.4,
        leading=11,
        alignment=TA_CENTER,
        textColor=SLATE,
        spaceBefore=2,
        spaceAfter=7,
    )
    s["TableHeader"] = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.1,
        leading=10,
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    s["TableCell"] = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10,
        textColor=colors.HexColor("#0F172A"),
    )
    s["TableCellCenter"] = ParagraphStyle(
        "TableCellCenter",
        parent=s["TableCell"],
        alignment=TA_CENTER,
    )
    s["Callout"] = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.9,
        leading=12.5,
        textColor=colors.HexColor("#78350F"),
    )
    return s


def scaled_image(path: Path, max_width: float, max_height: float = 4.2 * inch) -> Image:
    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / float(w)
    disp_w = max_width
    disp_h = disp_w * aspect
    if disp_h > max_height:
        disp_h = max_height
        disp_w = disp_h / aspect
    return Image(str(path), width=disp_w, height=disp_h)


def make_table(rows, col_widths, styles, align_left_cols=(0,)):
    formatted = []
    for r_idx, row in enumerate(rows):
        out_row = []
        for c_idx, val in enumerate(row):
            if r_idx == 0:
                out_row.append(Paragraph(str(val), styles["TableHeader"]))
            else:
                st = styles["TableCell"] if c_idx in align_left_cols else styles["TableCellCenter"]
                out_row.append(Paragraph(str(val), st))
        formatted.append(out_row)

    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def draw_cover_and_chrome(canvas, doc):
    canvas.saveState()
    page_num = doc.page
    w, h = A4
    if page_num == 1:
        # Clean top accent bar & footer on cover page
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 18, w, 18, fill=1, stroke=0)
        canvas.setFillColor(ACCENT_BLUE)
        canvas.rect(0, h - 22, w, 4, fill=1, stroke=0)
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(SLATE)
        canvas.drawCentredString(w / 2, 26, "School of Electrical Engineering and Computer Science (SEECS) | NUST Islamabad")
    else:
        # Running header & page numbering on body/reference pages
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(SLATE)
        canvas.drawString(0.65 * inch, h - 28, "CS320 Term Project | ECG Arrhythmia Classification on VitalDB")
        canvas.drawRightString(w - 0.65 * inch, h - 28, "BSAI-2k24 | Fall 2026")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, h - 33, w - 0.65 * inch, h - 33)
        canvas.drawCentredString(w / 2, 24, f"Page {page_num - 1}")
    canvas.restoreState()


def build_report(out_pdf: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    res = root / "results"
    comp = res / "comparison"
    ahmad = res / "results_sadia_ahmad_p0"
    saliha = res / "results_saliha_waqas"

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.55 * inch,
        title="CS320 Technical Report - ECG Arrhythmia Classification",
        author="Sadia Halima, Sadia Ahmad, Saliha Waqas",
    )

    S = build_styles()
    W = A4[0] - 1.3 * inch
    story = []

    # ==================== PAGE 1: COVER PAGE ====================
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph(
        "<b>National University of Sciences &amp; Technology (NUST)</b><br/>"
        "School of Electrical Engineering and Computer Science (SEECS)<br/>"
        "Department of Computing",
        ParagraphStyle("Inst", fontName="Helvetica-Bold", fontSize=12, leading=17, alignment=TA_CENTER, textColor=NAVY),
    ))
    story.append(Spacer(1, 0.18 * inch))
    story.append(Paragraph(
        "CS320: Artificial Neural Networks &amp; Deep Learning — BSAI-2k24, Fall 2026<br/>"
        "<b>TERM PROJECT TECHNICAL REPORT</b>",
        ParagraphStyle("Course", fontName="Helvetica", fontSize=10.5, leading=15, alignment=TA_CENTER, textColor=SLATE),
    ))
    story.append(Spacer(1, 0.32 * inch))

    banner = Table(
        [[Paragraph(
            "<b>ECG Arrhythmia Classification Using Deep Learning</b><br/><br/>"
            "<font size='10.5'>A Controlled Comparison of Class-Taught 1D CNN Architectures (VGG, Inception, ResNet, Dilated ResNet) "
            "and Feature-Based Baselines Under Patient-Disjoint Evaluation on the VitalDB Arrhythmia Database</font>",
            ParagraphStyle("Banner", fontName="Helvetica-Bold", fontSize=16, leading=21, alignment=TA_CENTER, textColor=colors.white),
        )]],
        colWidths=[W],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 20),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 20),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.32 * inch))

    meta_tbl = make_table(
        [
            ["Course Field", "Project Details"],
            ["Project Type", "Independently Proposed Term Project (Approved Baseline & VitalDB Dataset)"],
            ["Course Instructor", "Dr. Sadia Shakil"],
            ["Submission Deadline", "December 21, 2026"],
            ["GitHub Repository", "https://github.com/sadia0900/ANN_Project- (branch: main)"],
            ["Educational Scope", "Machine-learning research exercise for educational use only; not for clinical deployment"],
        ],
        [1.7 * inch, W - 1.7 * inch],
        S,
        align_left_cols=(0, 1),
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 0.28 * inch))

    story.append(Paragraph("<b>Submitted By (Group of Three)</b>", ParagraphStyle("SubBy", fontName="Helvetica-Bold", fontSize=11, textColor=NAVY, spaceAfter=6)))
    members_tbl = make_table(
        [
            ["No.", "Group Member", "Registration No.", "Assigned Scope"],
            ["1", "Sadia Halima", "506955", "Data protocol, locked splits, B1 (MLP), B2 (Plain 1D CNN), H1 leakage, E8 noise test"],
            ["2", "Sadia Ahmad", "524254", "M1 (1D VGG), M2 (1D Inception), evaluation & bootstrap CIs, E3 imbalance, E7 calibration"],
            ["3", "Saliha Waqas", "514254", "M3 (1D ResNet), M4 (Dilated ResNet), E4/H4 reg/aug ablation, E5 error & IG/occlusion"],
        ],
        [0.45 * inch, 1.35 * inch, 1.05 * inch, W - 2.85 * inch],
        S,
        align_left_cols=(1, 3),
    )
    story.append(members_tbl)
    story.append(Spacer(1, 0.28 * inch))

    # Abstract box on cover or start of page 2? Instructions say 8-12 pages excluding cover page -> put Abstract at top of Page 2!
    callout = Table(
        [[Paragraph(
            "<b>Educational Use Notice:</b> This work is an academic coursework study conducted for CS320 at NUST SEECS. "
            "Trained models are research prototypes evaluated on public de-identified PhysioNet data and are not intended "
            "for clinical diagnosis, patient monitoring, or medical decision-making.",
            S["Callout"],
        )]],
        colWidths=[W],
    )
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(callout)
    story.append(PageBreak())

    # ==================== PAGE 2: ABSTRACT + SECTION 1 ====================
    story.append(Paragraph("Abstract", S["H1"]))
    story.append(Paragraph(
        "Automatic classification of cardiac arrhythmias during surgery requires models that generalize to unseen patients "
        "rather than memorizing patient-specific ECG morphology. Using 45,032 clean 10-second Lead II windows (5,000 samples at 500 Hz) "
        "from 482 surgical cases in the VitalDB Arrhythmia Database (PhysioNet v1.0.0), we conduct a controlled comparison across six "
        "CS320 neural architectures under strict patient-disjoint evaluation (337 train / 72 validation / 73 test cases). First, comparing "
        "window-level random splitting against patient-disjoint splitting across three partitions reveals severe patient-leakage optimism: "
        "a plain 3-block 1D CNN drops from 0.8448 to 0.4160 Macro-F1 (+0.4288 leakage gap), while a 24-feature MLP drops from 0.6839 to 0.4762. "
        "Second, on locked Partition 0 (6,760 test windows across six main rhythm classes), unregularized deep 1D CNNs—VGG1D (0.4319 Macro-F1) "
        "and Inception1D (0.4106 Macro-F1, using 8.3x fewer parameters via 1x1 bottlenecks)—overfit training patients and trail the handcrafted MLP "
        "(0.4849). Introducing residual skip connections with 1x1 projection shortcuts (ResNet1D, 0.4970) and mixed dilations d=1,2,3 (DilatedResNet1D, "
        "0.5046) surpasses both baselines, and combining Dropout, L2 weight decay, and raw waveform augmentations achieves 0.5372 Macro-F1 "
        "(95% patient-bootstrap CI [0.4411, 0.5888]; 90.19% accuracy; 0.974 F1 on AFIB/AFL). Class-weighting boosts balanced accuracy (0.4810) "
        "and Focal loss improves calibration (0.0534 ECE) and ventricular ectopy F1 (0.704), though all models score 0.000 F1 on the ultra-rare "
        "WAP/MAT class. Integrated Gradients confirm clinically plausible QRS attention (1.79x–5.56x enrichment), while noise stress and "
        "bad-quality analyses expose persistent overconfidence on corrupted signals.",
        S["Body"],
    ))

    story.append(Paragraph("1. Problem, Dataset and Task", S["H1"]))
    story.append(Paragraph("1.1 Clinical Motivation and Core Research Question", S["H2"]))
    story.append(Paragraph(
        "Intraoperative electrocardiograms (ECGs) exhibit rapid autonomic shifts, surgical stimulation artifacts, and anaesthetic drug effects "
        "that differ markedly from ambulatory Holter monitoring. Because manual review of continuous operating-room ECG streams is slow, "
        "automated rhythm classification offers decision-support value—provided classifiers generalize to completely unseen surgical patients. "
        "When windows from the same patient appear in both training and test splits, neural networks can exploit individual QRS shapes, "
        "baseline heart rate, and electrode characteristics rather than true arrhythmia signatures. This study addresses two questions: "
        "(1) how severely random window splitting overstates intraoperative ECG generalization compared with patient-disjoint evaluation, and "
        "(2) whether controlled 1D CNN architectures taught in CS320 outperform simple handcrafted-feature and plain-CNN baselines on unseen patients.",
        S["Body"],
    ))

    story.append(Paragraph("1.2 VitalDB Arrhythmia Database and Windowing Protocol", S["H2"]))
    story.append(Paragraph(
        "We use the VitalDB Arrhythmia Database v1.0.0 (Eun et al., 2026), comprising 734,528 seconds of annotated intraoperative Lead II ECG "
        "(track SNUADC/ECG_II at 500 Hz) across 482 surgical cases, with over 660,000 beats consensus-validated by five anesthesiologists "
        "(Cohen's kappa = 0.930 +/- 0.130). Following the official database layout, annotation CSVs (time_second, beat_type, rhythm_label, "
        "bad_signal_quality) are aligned to the annotated stretch [analysis_start_time_sec, analysis_end_time_sec] per case. Non-overlapping "
        "10-second windows (5,000 samples; stride 10 s) are extracted so that no temporal overlap inflates the random-split leakage reference. "
        "A window receives a main-task label only when it contains at least 4 beats, has no beat-free gap exceeding 4.0 s, has finite non-flatline "
        "samples, has zero bad_signal_quality flags, and at least 90% of its beats share one rhythm_label.",
        S["Body"],
    ))

    story.append(Paragraph("1.3 Target Classes, Exclusions and Locked Patient-Disjoint Splits", S["H2"]))
    story.append(Paragraph(
        "Four categories from the 10-class annotation taxonomy had too few cases with clean 10-second windows for reliable patient-disjoint "
        "val/test stratification—AVB (10 cases), SVTA (11 cases), VT (8 cases), and Unclassifiable (1 case)—and were excluded rather than "
        "merged into a heterogeneous 'Other' class. Noise and bad_signal_quality windows were separated from training and retained in metadata "
        "for Experiment E5/E8. Across all 482 cases, 45,032 clean main-task windows span six rhythm categories (Table 1). Deterministic case-level "
        "splits (~70/15/15; seed=42) assign 337 training patients (31,349 windows), 72 validation patients (6,923 windows), and 73 test patients "
        "(6,760 windows) in Partition 0 (patient_p0.csv), with zero case_id overlap verified programmatically.",
        S["Body"],
    ))

    t1 = make_table(
        [
            ["Main Rhythm Class", "Total Clean Windows", "Train (p0)", "Val (p0)", "Test (p0)", "Clinical Role / Challenge"],
            ["Normal Sinus Rhythm (N)", "28,680 (63.7%)", "19,968", "4,359", "4,353", "Majority baseline rhythm"],
            ["Atrial Fibrillation / Flutter (AFIB/AFL)", "10,953 (24.3%)", "7,618", "1,713", "1,622", "Irregular RR, absent P waves"],
            ["Sinus Node Dysfunction (SND)", "1,998 (4.4%)", "1,374", "324", "300", "Bradycardia / sinus pauses"],
            ["Patterned Ventricular Ectopy (PVE)", "1,380 (3.1%)", "973", "246", "161", "Wide bizarre ectopic QRS bursts"],
            ["Patterned Atrial Ectopy (PAE)", "1,180 (2.6%)", "803", "177", "200", "Subtle premature atrial morphology"],
            ["Wandering / Multifocal Atrial (WAP/MAT)", "841 (1.9%)", "613", "104", "124", "Ultra-rare; very few unique cases"],
            ["Total Main-Task Dataset", "45,032 (100%)", "31,349", "6,923", "6,760", "337 / 72 / 73 patient-disjoint cases"],
        ],
        [2.05 * inch, 1.05 * inch, 0.72 * inch, 0.65 * inch, 0.65 * inch, W - 5.12 * inch],
        S,
        align_left_cols=(0, 5),
    )
    story.append(KeepTogether([
        t1,
        Paragraph("Table 1: Distribution of clean 10-second windows across the six main rhythm classes and locked Partition 0 splits.", S["Caption"]),
    ]))

    # ==================== SECTION 2: BASELINE & PROPOSED ====================
    story.append(Paragraph("2. Baseline and Proposed Approach", S["H1"]))
    story.append(Paragraph("2.1 CS320-Aligned Reference Baselines (B1 and B2)", S["H2"]))
    story.append(Paragraph(
        "In accordance with course guidelines forbidding ensemble or pretrained baselines and emphasizing models covered in lectures, "
        "we replaced the classical Random Forest proposal idea with two strictly non-ensemble, randomly initialized CS320 neural baselines: "
        "(1) B1 (MLPBaseline, 3,878 parameters): a two-hidden-layer network (64 -> 32 units, ReLU, Dropout 0.2) trained on 24 handcrafted "
        "ECG features extracted via NeuroKit2 and SciPy Welch PSD (peak count, HR/RR stats, SDNN, RMSSD, pNN50, pNN20, Poincare SD1/SD2, "
        "R-amplitude, QRS width/slope, signal skewness/kurtosis, and QRS/low-frequency bandpower ratios), imputed and standardized strictly "
        "using training-fold statistics; and (2) B2 (Plain1DCNN, 73,350 parameters): the 1D counterpart of the course's suggested 3-block CNN "
        "(Conv1d 32 -> 64 -> 128 filters, kernel 7, BatchNorm, ReLU, MaxPool1d(4), Global Average Pooling, Linear(6)), without residual "
        "connections, dropout, or augmentation.",
        S["Body"],
    ))

    story.append(Paragraph("2.2 Controlled Progression of Week-13 Deep Architectures (M1–M4)", S["H2"]))
    story.append(Paragraph(
        "To isolate the effect of each architectural principle taught in CS320 Week 13 without resorting to ad-hoc trials, we evaluate "
        "four progressive 1D CNN architectures trained from random Kaiming initialization (Figure 1):",
        S["Body"],
    ))
    for b in [
        "<b>• M1 — 1D VGG-Style CNN (408,998 params):</b> Stacks pairs of small kernel-3 convolutions with BatchNorm and ReLU across four stages (32->64->128->256) and MaxPool1d(2), followed by GAP -> Dropout(0.3) -> FC(64->6). Stacking three k=3 layers yields a receptive field of 7 with three intervening nonlinearities instead of one (using 36,864 vs. 28,672 weights at C=64 in 1D, trading modest parameter growth for richer feature composition).",
        "<b>• M2 — 1D Inception CNN (49,518 params):</b> Replaces single-scale blocks with three parallel multi-scale Inception1D modules (branches k=1, 1x1->k=3, 1x1->k=5, and MaxPool->1x1 concatenated along channels: 80->120->160). Using 1x1 bottlenecks before k=5 reduces weights and MACs by 77.5% (4,608 vs. 20,480 weights at C_in=128, C_out=32), capturing sharp QRS spikes and broader P/T waves with 8.3x fewer parameters than M1.",
        "<b>• M3 — 1D ResNet (392,358 params):</b> Uses a kernel-7 stem at full 500 Hz resolution followed by 3 stages x 2 residual blocks (32->64->128, kernel 5). Each block learns F(x) = Conv-BN-ReLU-Dropout-Conv-BN added to a shortcut y = ReLU(F(x) + shortcut(x)), using a 1x1 projection shortcut W_s when stride=2 or channel width doubles. The identity derivative d(x+F)/dx = I + dF/dx mitigates gradient degradation.",
        "<b>• M4 — Mixed Dilated 1D ResNet (392,358 params):</b> Identical to M3 in parameter count and depth, but applies mixed stage-wise dilations d=(1, 2, 3) across the three stages. Effective kernel size grows as K_eff = d(K-1)+1 (5, 9, and 13 samples per conv) to span multi-beat rhythm context while avoiding gridding artifacts caused by repeating identical dilation rates.",
    ]:
        story.append(Paragraph(b, S["Bullet"]))

    story.append(Spacer(1, 0.06 * inch))
    story.append(KeepTogether([
        scaled_image(comp / "architecture_diagram.png", W, max_height=3.0 * inch),
        Paragraph("Figure 1: Architectural progression from baselines (B1, B2) through Week-13 CS320 1D CNN architectures (M1–M4).", S["Caption"]),
    ]))

    story.append(Paragraph("2.3 Preprocessing, Loss, Optimization and Regularization Choices", S["H2"]))
    story.append(Paragraph(
        "Preprocessing normalization differs deliberately by experimental need: B2 uses per-window z-scoring as a raw morphology baseline, "
        "whereas M1–M4 use global training-set standardization (x - mu_train) / sd_train estimated from 2,000 training windows because "
        "per-window z-scoring erases amplitude information and would nullify amplitude-scaling augmentation in E4. All architecture comparisons "
        "(E1) use unweighted Cross-Entropy, Adam (lr=1e-3), ReduceLROnPlateau (factor=0.5, patience=3 on validation Macro-F1), and early stopping "
        "(patience=7, max 30 epochs) so architectural differences remain strictly isolated. Imbalance handling (E3) compares unweighted CE, "
        "training-fold inverse Class-Weighted CE, and Multi-Class Focal Loss (gamma=2.0), while E4 isolates Dropout (0.2, 0.5), L2 weight decay "
        "(1e-4, 1e-3), zero-padded time shift, multiplicative amplitude scaling, and SNR-calibrated Gaussian noise on raw training signals.",
        S["Body"],
    ))

    # ==================== SECTION 3: EXPERIMENTAL SETUP ====================
    story.append(Paragraph("3. Experimental Setup", S["H1"]))
    story.append(Paragraph(
        "All deep models were trained on Google Colab NVIDIA T4 GPUs using PyTorch, NumPy, Pandas, SciPy, NeuroKit2, and Scikit-learn with "
        "fixed random seed 42. Best checkpoints were selected strictly by validation Macro-F1; the 6,760-window test set (73 unseen patients) "
        "was evaluated exactly once per final configuration. Uncertainty is quantified via 1,000-resample patient-level bootstrapping (resampling "
        "case_id with replacement to preserve intra-patient correlation). Eight controlled experiments structure our study: "
        "<b>E1</b> (architecture comparison B1–M4), <b>E2/H1</b> (random vs. patient-disjoint splits across p0–p2), <b>E3/H3</b> (imbalance losses on M1), "
        "<b>E4/H4</b> (10-run regularization/augmentation ablation on M3/M4), <b>E5/H5</b> (confusion, case-level, beat-count, signal-quality, and "
        "Integrated Gradients/occlusion QRS saliency), <b>E7</b> (10-bin ECE and validation-fitted temperature scaling), and <b>E8</b> (SNR 20, 10, 5, 0 dB stress test).",
        S["Body"],
    ))

    # ==================== SECTION 4: RESULTS ====================
    story.append(Paragraph("4. Results and Controlled Comparisons", S["H1"]))
    story.append(Paragraph("4.1 Unified Model Progression on Locked Partition 0 (E1 & Best H4)", S["H2"]))
    story.append(Paragraph(
        "Table 2 and Figure 2 summarize the controlled comparison across all baselines and CS320 architectures on identical Partition 0 test patients. "
        "Surprisingly, unregularized M1 (VGG1D, 0.4319 Macro-F1) and M2 (Inception1D, 0.4106) underperformed both B1 (MLP, 0.4849) and B2 "
        "(PlainCNN, 0.4484). Inspection of training curves (Figure 4) explains why: M1's training loss fell rapidly to 0.105 while validation "
        "Macro-F1 oscillated sharply (0.4096 down to 0.0161), indicating patient-specific memorization without regularization. In contrast, "
        "skip connections in M3 (ResNet1D) raised Macro-F1 to 0.4970 (+0.0486 over B2, +0.0651 over M1) and overall accuracy to 86.73%. "
        "Adding mixed dilations (M4) further improved Macro-F1 to 0.5046 and Balanced Accuracy to 0.5111 with zero extra weights. Finally, "
        "pairing M3 with Dropout(0.2), L2(1e-4), and waveform augmentations (all_reg_aug) achieved the best test Macro-F1 of 0.5372 and 90.19% accuracy.",
        S["Body"],
    ))

    t2 = make_table(
        [
            ["Model / Run (Partition 0)", "Params", "Test Macro-F1 (95% CI)", "Bal. Acc", "PR-AUC", "Accuracy"],
            ["B1: MLP (Handcrafted Features)", "3,878", "0.4849 (-)", "0.4848", "-", "-"],
            ["B2: Plain 1D CNN (Common Baseline)", "73,350", "0.4484 (-)", "0.4823", "-", "-"],
            ["M1: 1D VGG (Unweighted CE)", "408,998", "0.4319 [0.3501, 0.5114]", "0.4344", "0.4537", "0.7879"],
            ["M2: 1D Inception (1x1 Bottleneck)", "49,518", "0.4106 [0.3263, 0.4710]", "0.4579", "0.4599", "0.7877"],
            ["M3: 1D ResNet (ref_p0)", "392,358", "0.4970 [0.4114, 0.5666]", "0.4989", "0.4964", "0.8673"],
            ["M4: Dilated 1D ResNet (d=1,2,3)", "392,358", "0.5046 [0.3988, 0.5743]", "0.5111", "0.5250", "0.8691"],
            ["M3 + Dropout(0.5)", "392,358", "0.5170 [0.4256, 0.5763]", "<b>0.5329</b>", "<b>0.5611</b>", "0.8858"],
            ["M3 + All Reg & Aug (all_reg_aug)", "392,358", "<b>0.5372</b> [0.4411, 0.5888]", "0.5266", "0.5586", "<b>0.9019</b>"],
        ],
        [2.2 * inch, 0.65 * inch, 1.55 * inch, 0.65 * inch, 0.62 * inch, W - 5.67 * inch],
        S,
        align_left_cols=(0,),
    )
    story.append(KeepTogether([
        t2,
        Paragraph("Table 2: Controlled model comparison on Partition 0 (6,760 test windows across 73 unseen patients; 1,000-bootstrap 95% CIs).", S["Caption"]),
    ]))

    story.append(KeepTogether([
        scaled_image(comp / "model_progression_p0.png", W * 0.92, max_height=2.45 * inch),
        Paragraph("Figure 2: Partition 0 Test Macro-F1 progression across baselines and CS320 architectures with 95% patient-bootstrap error bars.", S["Caption"]),
    ]))

    story.append(Paragraph("4.2 Patient-Leakage Quantification (Experiment E2 / H1)", S["H2"]))
    story.append(Paragraph(
        "Evaluating B1 and B2 across three partitions (p0, p1, p2) under both patient-disjoint and random window-level splits (Table 3, Figure 3) "
        "quantifies severe leakage inflation. Under random splitting, B2_PlainCNN achieves 0.8448 +/- 0.0332 Macro-F1 because windows from the same "
        "patient appear in both train and test; on unseen patients, Macro-F1 collapses to 0.4160 +/- 0.0288 (a +0.4288 gap, or 50.8% relative drop). "
        "B1_MLP shows a smaller yet substantial +0.2077 gap (0.6839 vs. 0.4762), demonstrating that raw waveform CNNs memorize patient identity far "
        "more aggressively than summary HRV/QRS features when patient boundaries are violated.",
        S["Body"],
    ))

    t3 = make_table(
        [
            ["Baseline Model (3 Partitions)", "Metric", "Patient-Disjoint (Mean +/- SD)", "Random Window (Mean +/- SD)", "Leakage Gap", "Relative Drop"],
            ["B1: MLP (Handcrafted Features)", "Macro-F1", "0.4762 +/- 0.0202", "0.6839 +/- 0.0057", "+0.2077", "30.4%"],
            ["B1: MLP (Handcrafted Features)", "Bal. Acc", "0.4815 +/- 0.0028", "0.6469 +/- 0.0014", "+0.1653", "25.6%"],
            ["B2: Plain 1D CNN (Raw ECG)", "Macro-F1", "0.4160 +/- 0.0288", "0.8448 +/- 0.0332", "+0.4288", "50.8%"],
            ["B2: Plain 1D CNN (Raw ECG)", "Bal. Acc", "0.4615 +/- 0.0266", "0.8588 +/- 0.0211", "+0.3973", "46.3%"],
        ],
        [1.95 * inch, 0.72 * inch, 1.35 * inch, 1.35 * inch, 0.75 * inch, W - 6.12 * inch],
        S,
        align_left_cols=(0,),
    )
    story.append(KeepTogether([
        t3,
        Paragraph("Table 3: Experiment E2/H1 generalization gap between patient-disjoint and random window splits across partitions p0–p2.", S["Caption"]),
    ]))

    story.append(KeepTogether([
        scaled_image(res / "h1_gap.png", W * 0.78, max_height=2.35 * inch),
        Paragraph("Figure 3: Visual comparison of patient-leakage optimism (random vs. patient-disjoint Macro-F1) for B1 and B2.", S["Caption"]),
    ]))

    story.append(Paragraph("4.3 Learning Curves and Class-Wise Performance", S["H2"]))
    story.append(Paragraph(
        "Figure 4 plots training loss and validation Macro-F1 across epochs for M1–M4 and M3+Reg/Aug. Regularized M3 (all_reg_aug) stops earliest "
        "(epoch 3 best val Macro-F1 = 0.4302) before overfitting patient idiosyncrasies, whereas M4 reaches the highest validation peak (0.4586 @ "
        "epoch 21). Table 4 details per-class test F1 on Partition 0: major rhythms (N up to 0.936 F1; AFIB/AFL up to 0.974 F1, 0.996 PR-AUC) "
        "and PVE (0.721 F1) are detected accurately by regularized ResNet, while M4 excels on Patterned Atrial Ectopy (0.425 F1, 0.463 PR-AUC). "
        "Conversely, WAP/MAT receives 0.000 F1 across every model in the study, capping 6-class Macro-F1.",
        S["Body"],
    ))

    story.append(KeepTogether([
        scaled_image(comp / "learning_curves_architectures.png", W, max_height=2.35 * inch),
        Paragraph("Figure 4: Training loss and validation Macro-F1 trajectories for M1–M4 and M3 + All Reg & Aug on Partition 0.", S["Caption"]),
    ]))

    t4 = make_table(
        [
            ["Model (Partition 0)", "N (4,353)", "AFIB/AFL (1,622)", "SND (300)", "PVE (161)", "PAE (200)", "WAP/MAT (124)", "Macro-F1"],
            ["B1: MLP (Features)", "<b>0.937</b>", "0.921", "0.024", "0.508", "<b>0.519</b>", "0.000", "0.485"],
            ["B2: Plain 1D CNN", "0.869", "0.835", "0.277", "0.658", "0.052", "0.000", "0.448"],
            ["M1: 1D VGG (CE)", "0.847", "0.887", "0.341", "0.386", "0.131", "0.000", "0.432"],
            ["M2: 1D Inception (CE)", "0.873", "0.766", "0.164", "0.565", "0.096", "0.000", "0.411"],
            ["M3: 1D ResNet (ref)", "0.922", "0.927", "0.325", "0.618", "0.190", "0.000", "0.497"],
            ["M4: Dilated ResNet", "0.926", "0.950", "0.066", "0.660", "0.425", "0.000", "0.505"],
            ["M3 + All Reg & Aug", "0.936", "<b>0.974</b>", "<b>0.544</b>", "<b>0.721</b>", "0.048", "0.000", "<b>0.537</b>"],
        ],
        [1.5 * inch, 0.72 * inch, 0.92 * inch, 0.72 * inch, 0.72 * inch, 0.72 * inch, 0.85 * inch, W - 6.15 * inch],
        S,
        align_left_cols=(0,),
    )
    story.append(KeepTogether([
        t4,
        Paragraph("Table 4: Per-class test F1-scores across all models on Partition 0 (test support counts shown in column headers).", S["Caption"]),
    ]))

    story.append(Paragraph("4.4 Class-Imbalance Losses (E3) and Probability Calibration (E7)", S["H2"]))
    story.append(Paragraph(
        "Experiment E3 evaluated Weighted CE and Focal Loss (gamma=2.0) on M1 (VGG1D, selected by E1 validation F1: 0.4096 vs. 0.3740 for Inception1D). "
        "As shown in Table 5 and Figure 5, Weighted CE achieved the highest Balanced Accuracy (0.4810, +0.0466 over CE) by boosting minority recall "
        "(PVE recall 0.969, PAE recall 0.230), but precision drops lowered Macro-F1 (0.3897) and degraded uncalibrated ECE (0.1466). Focal Loss "
        "attained the highest validation F1 (0.4159), strongest test PR-AUC (0.4707), highest PVE F1 (0.704), and lowest calibration error "
        "(0.0534 ECE), though AFIB/AFL recall dropped (0.264). For E7, all uncalibrated networks were overconfident (T > 1): validation-fitted "
        "temperature scaling improved test ECE for M1 CE (0.0893 -> 0.0734, T=2.116) and M1 Weighted CE (0.1466 -> 0.1343, T=3.005), left Focal "
        "nearly unchanged (0.0534 -> 0.0538, T=1.261), and over-softened M2 Inception1D (0.0877 -> 0.2123, T=2.832) due to val-test patient shift (Figure 6).",
        S["Body"],
    ))

    t5 = make_table(
        [
            ["E3 / E7 Run (M1 & M2)", "Best Val F1", "Test Macro-F1", "Test BalAcc", "Test PR-AUC", "Val NLL (Pre->Post)", "Test ECE (Pre->Post)", "Temp T"],
            ["M1: VGG1D (CE)", "0.4096", "<b>0.4319</b>", "0.4344", "0.4537", "1.057 -> 0.796", "0.0893 -> 0.0734", "2.116"],
            ["M2: Inception1D (CE)", "0.3740", "0.4106", "0.4579", "0.4599", "1.750 -> 1.100", "0.0877 -> 0.2123", "2.832"],
            ["M1: VGG1D (Weighted CE)", "0.3785", "0.3897", "<b>0.4810</b>", "0.4485", "1.778 -> 1.178", "0.1466 -> 0.1343", "3.005"],
            ["M1: VGG1D (Focal Loss)", "<b>0.4159</b>", "0.3680", "0.4395", "<b>0.4707</b>", "0.955 -> 0.934", "<b>0.0534 -> 0.0538</b>", "1.261"],
        ],
        [1.45 * inch, 0.65 * inch, 0.78 * inch, 0.68 * inch, 0.72 * inch, 0.98 * inch, 1.05 * inch, W - 6.31 * inch],
        S,
        align_left_cols=(0,),
    )
    story.append(KeepTogether([
        t5,
        Paragraph("Table 5: Experiment E3 (class-imbalance losses) and E7 (10-bin ECE and validation-fitted temperature scaling) results.", S["Caption"]),
    ]))

    story.append(KeepTogether([
        scaled_image(comp / "learning_curves_e3_imbalance.png", W, max_height=2.2 * inch),
        Paragraph("Figure 5: E3 learning curves comparing Unweighted CE, Class-Weighted CE, and Focal Loss on VGG1D.", S["Caption"]),
    ]))

    # Side-by-side reliability diagrams
    rel_pair = Table(
        [[
            scaled_image(ahmad / "e1_vgg1d_ce" / "reliability_diagram.png", W * 0.48, max_height=2.0 * inch),
            scaled_image(ahmad / "e3_vgg1d_focal" / "reliability_diagram.png", W * 0.48, max_height=2.0 * inch),
        ]],
        colWidths=[W * 0.5, W * 0.5],
    )
    story.append(KeepTogether([
        rel_pair,
        Paragraph("Figure 6: E7 reliability diagrams (before vs. after temperature scaling) for M1 VGG1D (CE, left) and Focal Loss (right).", S["Caption"]),
    ]))

    story.append(Paragraph("4.5 Regularization & Augmentation Ablation (E4/H4) and Noise Stress Test (E8)", S["H2"]))
    story.append(Paragraph(
        "Table 6 lists all 10 controlled H4 runs on ResNet1D (M3). Individually, strong L2 (1e-3, 0.3837) and amplitude scaling alone (0.4007) "
        "underfit or disrupted morphology, whereas heavy Dropout(0.5) raised Macro-F1 to 0.5170 and combining mild Dropout(0.2), L2(1e-4), "
        "time shift, amplitude scaling, and Gaussian noise (all_reg_aug) achieved the overall peak of 0.5372 Macro-F1 (90.19% accuracy). "
        "In E8 (Figure 7), B1_MLP remained resilient down to 5 dB SNR (clean 0.4762 -> 0 dB 0.4277; robustness area 0.4733 +/- 0.0141; "
        "real low-quality 0.4474), whereas unaugmented B2_PlainCNN collapsed immediately under additive noise (0.4160 -> 0.2089 at 20 dB -> "
        "0.0881 at 0 dB; robustness area 0.1209 +/- 0.0426; real low-quality 0.3076), proving raw-CNN fragility without noise augmentation.",
        S["Body"],
    ))

    t6 = make_table(
        [
            ["H4 Run (M3 ResNet1D Base)", "Best Ep", "Val Macro-F1", "Test Macro-F1 (95% CI)", "Bal. Acc", "Accuracy"],
            ["ref (M3 unregularized)", "16", "0.4122", "0.4970 [0.4114, 0.5666]", "0.4989", "0.8673"],
            ["m4_ref (M4 mixed dilation 1,2,3)", "21", "<b>0.4586</b>", "0.5046 [0.3988, 0.5743]", "0.5111", "0.8691"],
            ["dropout_0.2", "5", "0.4627", "0.4401 [0.3656, 0.5141]", "0.4334", "0.8204"],
            ["dropout_0.5", "11", "0.4177", "0.5170 [0.4256, 0.5763]", "<b>0.5329</b>", "0.8858"],
            ["l2_1e-4", "13", "0.4052", "0.4905 [0.4183, 0.5470]", "0.5042", "0.8678"],
            ["l2_1e-3", "1", "0.3651", "0.3837 [0.2822, 0.4305]", "0.3948", "0.7976"],
            ["time_shift", "6", "0.4261", "0.4799 [0.3900, 0.5367]", "0.4979", "0.8388"],
            ["amp_scale", "5", "0.4252", "0.4007 [0.3257, 0.4766]", "0.3902", "0.8306"],
            ["noise_injection", "2", "0.4162", "0.4634 [0.3647, 0.5403]", "0.4734", "0.8241"],
            ["all_reg_aug (Drop0.2+L2 1e-4+All Aug)", "3", "0.4302", "<b>0.5372</b> [0.4411, 0.5888]", "0.5266", "<b>0.9019</b>"],
        ],
        [2.3 * inch, 0.55 * inch, 0.78 * inch, 1.55 * inch, 0.65 * inch, W - 5.83 * inch],
        S,
        align_left_cols=(0,),
    )
    story.append(KeepTogether([
        t6,
        Paragraph("Table 6: Controlled 10-run regularization and waveform augmentation ablation (E4/H4) on Partition 0.", S["Caption"]),
    ]))

    story.append(KeepTogether([
        scaled_image(res / "e8_curve.png", W * 0.76, max_height=2.25 * inch),
        Paragraph("Figure 7: Experiment E8 Macro-F1 degradation across SNR levels (20, 10, 5, 0 dB) and real low-quality segments.", S["Caption"]),
    ]))

    # ==================== SECTION 5: ERROR ANALYSIS & DISCUSSION ====================
    story.append(Paragraph("5. Error Analysis and Discussion", S["H1"]))
    story.append(Paragraph("5.1 Confusion Patterns, Patient Skew and Beat-Count Sensitivity (E5)", S["H2"]))
    story.append(Paragraph(
        "Confusion matrices (Figure 8 and E5 CSV logs) reveal systematic rather than random errors: across all models, 100% of WAP/MAT "
        "test windows (124/124 in M3 and M4) are misclassified as Normal Sinus (N), and most Patterned Atrial Ectopy errors collapse into N "
        "(171/200 in M3; 129/200 in M4). In M3, SND is frequently confused with N (112/300), AFIB/AFL (59/300), or WAP/MAT (40/300). "
        "Error rates also skew heavily across the 73 unseen test patients: median case error is only 2.56% for M3 (1.87% for M4), with 25% of "
        "patients having 0.00% error, whereas a small subset of atypical patients account for extreme errors (e.g., case 5065 at 97.5% in M3; "
        "case 5262 at 94.7% and case 6185 at 86.1% in M4). By beat count, slower-rate windows (4–9 beats/10 s, associated with SND/pauses) "
        "exhibit 23.3%–25.9% error in M3 (28.9%–63.3% in M4), versus only 9.4%–10.0% error on typical 10–12 beat windows.",
        S["Body"],
    ))

    cm_pair = Table(
        [[
            scaled_image(ahmad / "e1_vgg1d_ce" / "confusion_matrix.png", W * 0.48, max_height=2.35 * inch),
            scaled_image(ahmad / "e3_vgg1d_weighted_ce" / "confusion_matrix.png", W * 0.48, max_height=2.35 * inch),
        ]],
        colWidths=[W * 0.5, W * 0.5],
    )
    story.append(KeepTogether([
        cm_pair,
        Paragraph("Figure 8: Test confusion matrices for M1 VGG1D with Unweighted CE (left) vs. Weighted CE (right), showing improved minority recall.", S["Caption"]),
    ]))

    story.append(Paragraph("5.2 Clinical Saliency Verification and Quality-Group Overconfidence", S["H2"]))
    story.append(Paragraph(
        "Integrated Gradients (IG) and sliding occlusion maps (Figure 9) confirm that both M3 and M4 focus strongly within +/-100 ms of annotated "
        "R-peaks rather than background noise: IG QRS enrichment exceeds 1.0 across every learnable class in M3 (N: 1.79x, AFIB/AFL: 1.81x, "
        "SND: 5.26x, PVE: 2.98x, PAE: 3.88x) and M4 (N: 2.53x, AFIB/AFL: 1.40x, SND: 5.56x, PVE: 1.56x, PAE: 4.66x), with up to 89.6%–92.2% of "
        "top-5% salient samples falling inside QRS intervals. However, evaluating uncalibrated M3/M4 on excluded signal-quality groups exposes "
        "unsafe overconfidence: mean max-softmax probability remains 0.924 (M3) and 0.950 (M4) on bad_quality windows (n=3,557) and 0.900–0.937 "
        "on pure Noise (n=313), reinforcing the necessity of E7 calibration and signal-quality gating before clinical review.",
        S["Body"],
    ))

    story.append(KeepTogether([
        scaled_image(saliha / "m4_ref_p0" / "saliency_examples.png", W * 0.94, max_height=2.4 * inch),
        Paragraph("Figure 9: Integrated Gradients and occlusion saliency on representative M4 test windows, highlighting QRS-localized attribution.", S["Caption"]),
    ]))

    story.append(Paragraph("5.3 Evidence Assessment Against Hypotheses H1–H5", S["H2"]))
    for h_txt in [
        "<b>• H1 (Random vs. Patient-Disjoint Gap) — Supported:</b> Random splits inflate B2 Macro-F1 by +0.4288 and B1 by +0.2077 across 3 partitions.",
        "<b>• H2 (1D CNN vs. Feature Baselines) — Supported for Residual/Regularized CNNs:</b> M3 (0.4970), M4 (0.5046), and M3+Reg/Aug (0.5372) outperform both B1_MLP (0.4849) and B2_PlainCNN (0.4484), whereas unregularized M1/M2 trail B1 due to patient overfitting.",
        "<b>• H3 (Class-Imbalance Losses) — Partially Supported (Trade-off):</b> Weighted CE raises BalAcc (+0.0466) and minority recall, while Focal loss raises PVE F1 (0.704) and minimizes ECE (0.0534), though unweighted CE keeps highest M1 Macro-F1 (0.4319).",
        "<b>• H4 (Regularization & Augmentation) — Supported:</b> Dropout(0.5) (0.5170) and combined Reg+Aug (0.5372, 90.19% acc) substantially outperform unregularized M3 (0.4970), whereas weak isolated perturbations did not.",
        "<b>• H5 (Class Difficulty & Signal Quality) — Strongly Supported:</b> N and AFIB/AFL separate reliably (0.936–0.974 F1), whereas WAP/MAT (0.000) and PAE remain hard; noise collapses unaugmented B2 (0.088 at 0 dB) and triggers overconfidence.",
    ]:
        story.append(Paragraph(h_txt, S["Bullet"]))

    # ==================== SECTION 6: LIMITATIONS & CONCLUSION ====================
    story.append(Paragraph("6. Limitations and Conclusion", S["H1"]))
    story.append(Paragraph(
        "<b>Limitations:</b> (1) Data come from 482 intraoperative cases at a single hospital using single-lead (Lead II) ECG, limiting external "
        "generalizability; (2) four ultra-rare categories (AVB, SVTA, VT, Unclassifiable) were excluded and WAP/MAT (26 cases total) yielded 0.000 F1 "
        "across all models; (3) B2 used per-window z-scoring whereas M1–M4 used global training-set normalization to preserve amplitude-scaling "
        "augmentation in E4; (4) B1/B2 were evaluated across three partitions (p0–p2) while M1–M4 and ablations were evaluated on Partition 0 "
        "with 1,000-bootstrap patient CIs; (5) P-wave boundaries are unannotated in VitalDB, preventing quantitative P-wave saliency checks; "
        "(6) synthetic AWGN in E8 approximates rather than replicates surgical electrocautery artifacts; and (7) this academic prototype is strictly "
        "for educational use and not clinical deployment.",
        S["Body"],
    ))
    story.append(Paragraph(
        "<b>Conclusion:</b> Controlled experiments on VitalDB demonstrate that leakage-free patient-disjoint evaluation is vital to avoid "
        "overoptimistic arrhythmia metrics (+0.4288 Macro-F1 leakage on plain CNNs). While unregularized deep CNNs overfit patient traits, "
        "combining residual shortcuts, mixed dilations, dropout, weight decay, and waveform augmentation lifts patient-disjoint performance to "
        "0.5372 Macro-F1 (90.19% accuracy) with strong QRS-aligned interpretability. Future work should evaluate multi-partition runs for M1–M4, "
        "combine Focal loss with residual/augmented backbones, and incorporate explicit signal-quality rejection before classification.",
        S["Body"],
    ))

    # ==================== SECTION 7: INDIVIDUAL CONTRIBUTIONS ====================
    story.append(Paragraph("7. Individual Contributions", S["H1"]))
    story.append(Paragraph(
        "All three group members collaborated across experimental design, cross-review, and report preparation, and every member understands "
        "the complete pipeline from waveform preprocessing to interpretability for the individual viva (Table 7).",
        S["Body"],
    ))
    t7 = make_table(
        [
            ["Member (Reg. No.)", "Primary Technical Ownership", "Key Deliverables"],
            ["Sadia Halima (506955)", "VitalDB retrieval & 10s windowing (w10_s10), locked patient/random splits (p0–p2), 24 handcrafted features, B1 (MLP), B2 (Plain 1D CNN), E2/H1 leakage study, E8 SNR stress test", "src/download.py, src/preprocess.py, src/make_splits.py, src/train_mlp.py, src/train_cnn.py, src/noise_test.py, h1_table.csv, e8_curve.png"],
            ["Sadia Ahmad (524254)", "M1 (1D VGG), M2 (1D Inception with 1x1 bottlenecks), unified evaluation & 1000-bootstrap patient CIs, E3 imbalance losses (CE/Weighted/Focal), E7 ECE & temperature scaling, repo/Colab integration", "src/models/vgg1d.py, inception1d.py, src/losses/imbalance.py, src/evaluation/metrics.py, calibration.py, scripts/train_sadia_ahmad.py, compare_all_models.py"],
            ["Saliha Waqas (514254)", "M3 (1D ResNet with 1x1 projection shortcuts), M4 (Mixed Dilated ResNet d=1,2,3), H4/E4 10-run reg & augmentation ablation, E5 error analysis, Integrated Gradients & occlusion QRS saliency", "src/models/resnet1d.py, src/windows_loader.py, src/augment/waveform_aug.py, src/train_resnet.py, src/explain/saliency.py, src/analysis/run_analysis.py"],
        ],
        [1.3 * inch, 2.8 * inch, W - 4.1 * inch],
        S,
        align_left_cols=(0, 1, 2),
    )
    story.append(KeepTogether([t7, Paragraph("Table 7: Summary of individual group member contributions.", S["Caption"])]))

    # ==================== SECTION 8: REFERENCES & AI DISCLOSURE ====================
    story.append(PageBreak())
    story.append(Paragraph("8. References, External Code and AI-Tool Disclosure", S["H1"]))
    refs = [
        "[1] Eun, D., Shim, K., Lee, H., Lim, Y., Lim, H., Lee, H., & Lee, H.-C. (2026). VitalDB Arrhythmia Database: An Anesthesiologist-Validated Large-Scale Intraoperative Arrhythmia Dataset with Beat and Rhythm Labels (v1.0.0). PhysioNet. https://doi.org/10.13026/axd6-wm13",
        "[2] Goldberger, A. L., Amaral, L. A. N., Glass, L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation, 101(23), e215–e220.",
        "[3] Simonyan, K., & Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition (VGGNet). ICLR 2015.",
        "[4] Szegedy, C., Liu, W., Jia, Y., et al. (2015). Going Deeper with Convolutions (GoogLeNet / Inception). IEEE CVPR, 1–9.",
        "[5] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition (ResNet). IEEE CVPR, 770–778.",
        "[6] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). Focal Loss for Dense Object Detection. IEEE ICCV, 2980–2988.",
        "[7] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks (Temperature Scaling & ECE). ICML, 1321–1330.",
        "[8] Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks (Integrated Gradients). ICML, 3319–3328.",
        "[9] Clifford, G. D., Liu, C., Moody, B., et al. (2017). AF classification from a short single lead ECG recording: PhysioNet/CinC Challenge 2017.",
        "[10] Kiranyaz, S., Avci, O., Abdeljaber, O., et al. (2021). 1D convolutional neural networks and applications: A survey. Mechanical Systems and Signal Processing, 151, 107398.",
        "[11] Srivastava, N., Hinton, G., Krizhevsky, A., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. JMLR, 15(56), 1929–1958.",
        "[12] Shakil, S. (2026). CS320 Artificial Neural Networks & Deep Learning — Week 13 Lectures (CNN Landmark Architectures, Dilation & Upsampling). NUST SEECS.",
    ]
    for r in refs:
        story.append(Paragraph(r, ParagraphStyle("Ref", parent=S["Body"], fontSize=8.7, leading=12, leftIndent=16, firstLineIndent=-16, spaceAfter=3)))

    story.append(Paragraph("External Libraries and Code Acknowledgements", S["H2"]))
    story.append(Paragraph(
        "This project uses standard open-source scientific libraries: PyTorch, NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, NeuroKit2, "
        "and the official vitaldb Python package, along with data-loading conventions adapted from the official vitaldb/arrdb UsageNote repository. "
        "All model architectures, training scripts, controlled ablations, calibration modules, and automated unit tests (28 tests) were "
        "implemented and verified by the group in https://github.com/sadia0900/ANN_Project-.",
        S["Body"],
    ))

    story.append(Paragraph("Declaration of AI Tool Use", S["H2"]))
    story.append(Paragraph(
        "In accordance with CS320 course policy, the group declares the use of AI coding and writing assistants (Antigravity / Gemini and Claude) "
        "for scaffolding modular PyTorch code, debugging Colab/GitHub integration issues, implementing unit tests, generating ReportLab/Matplotlib "
        "visualization scripts, and editing technical prose in this report. All model choices, experimental protocols, code logic, results, "
        "and interpretations were reviewed, executed, verified, and approved by all three group members, who take full responsibility for the submission.",
        S["Body"],
    ))

    doc.build(story, onFirstPage=draw_cover_and_chrome, onLaterPages=draw_cover_and_chrome)
    print("Built report PDF:", out_pdf)


if __name__ == "__main__":
    build_report(Path("report/CS320_Term_Project_Technical_Report.pdf"))
