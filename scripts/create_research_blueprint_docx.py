#!/usr/bin/env python
"""Create the supervisor-facing research blueprint DOCX."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
OUT_PATH = OUT_DIR / "Multilingual_African_Sign_Language_Encoder_Research_Footprint_with_Literature_Review.docx"
MANIFEST_DIR = ROOT / "data" / "manifests"


ACCENT = RGBColor(31, 78, 121)
MUTED = RGBColor(91, 102, 112)
LIGHT_FILL = "EAF2F8"
PALE_FILL = "F6F8FA"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold: bool = False, color: RGBColor | None = None) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Arial"
    run.font.size = Pt(9.5)
    if color is not None:
        run.font.color.rgb = color
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def style_table(table, header: bool = True) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.style = "Table Grid"
    table.autofit = True
    if header and table.rows:
        set_repeat_table_header(table.rows[0])
        for cell in table.rows[0].cells:
            set_cell_shading(cell, LIGHT_FILL)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.bold = True
                    run.font.color.rgb = ACCENT


def add_bullet(doc: Document, text: str, level: int = 0) -> None:
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    p.paragraph_format.space_after = Pt(4)
    p.add_run(text)


def add_number(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(4)
    p.add_run(text)


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    style_table(table, header=False)
    cell = table.cell(0, 0)
    set_cell_shading(cell, PALE_FILL)
    p = cell.paragraphs[0]
    run = p.add_run(title)
    run.bold = True
    run.font.color.rgb = ACCENT
    run.font.name = "Arial"
    run.font.size = Pt(10.5)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(0)
    run2 = p2.add_run(body)
    run2.font.name = "Arial"
    run2.font.size = Pt(10)
    doc.add_paragraph()


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        set_cell_text(hdr[i], header, bold=True, color=ACCENT)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    style_table(table)
    doc.add_paragraph()


def load_manifest_counts() -> dict[str, str]:
    paths = {
        "unified_images": MANIFEST_DIR / "unified_images.json",
        "remote_word_videos": MANIFEST_DIR / "remote_word_videos.json",
        "remote_sentence_videos": MANIFEST_DIR / "remote_sentence_videos.json",
        "remote_landmarks": MANIFEST_DIR / "remote_landmarks.json",
        "remote_all_samples": MANIFEST_DIR / "remote_all_samples.json",
        "remote_inventory": MANIFEST_DIR / "remote_inventory.json",
    }
    counts = {}
    for key, path in paths.items():
        if not path.exists():
            counts[key] = "not generated yet"
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        meta = payload.get("metadata", {})
        n = meta.get("num_samples", meta.get("num_files", 0))
        size = meta.get("total_size_bytes", 0) or 0
        counts[key] = f"{n:,} records; {size / (1024 ** 3):.2f} GB listed"
    return counts


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)
    styles["Normal"].paragraph_format.line_spacing = 1.08
    styles["Normal"].paragraph_format.space_after = Pt(6)

    for style_name, size, color in [
        ("Title", 22, ACCENT),
        ("Subtitle", 11, MUTED),
        ("Heading 1", 16, ACCENT),
        ("Heading 2", 13, RGBColor(35, 35, 35)),
        ("Heading 3", 11.5, RGBColor(35, 35, 35)),
    ]:
        style = styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        if "Heading" in style_name or style_name == "Title":
            style.font.bold = True

    header = section.header.paragraphs[0]
    header.text = "Multilingual African Sign Language Encoder Research Footprint"
    header.runs[0].font.name = "Arial"
    header.runs[0].font.size = Pt(8)
    header.runs[0].font.color.rgb = MUTED

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.text = "Research blueprint"
    footer.runs[0].font.name = "Arial"
    footer.runs[0].font.size = Pt(8)
    footer.runs[0].font.color.rgb = MUTED
    return doc


def add_cover(doc: Document) -> None:
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Multilingual African Sign Language Encoder Research Footprint")

    subtitle = doc.add_paragraph(style="Subtitle")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("A step-by-step research blueprint for dataset harmonization, multimodal preprocessing, encoder training, and evaluation")

    doc.add_paragraph()
    add_table(
        doc,
        ["Field", "Description"],
        [
            ["Working project name", "AfriSignEncoder"],
            ["Research focus", "Multilingual representation learning for African sign languages"],
            ["Primary target languages", "Central African Sign Language, Ghanaian Sign Language, Kenyan Sign Language, South African Sign Language, Nigerian Sign Language"],
            ["Secondary/pretraining resources", "AfriSign, Sign-Bibles, PHOENIX-Weather, WLASL/AUTSL/CSL if needed for non-African pretraining baselines"],
            ["Prepared for", "Supervisor review"],
            ["Prepared on", date.today().isoformat()],
        ],
    )

    add_callout(
        doc,
        "Core research statement",
        "This project proposes a shared multimodal encoder that learns transferable visual, temporal, and pose-based representations across multiple low-resource African sign languages. The work emphasizes dataset standardization, signer-aware evaluation, and cross-lingual transfer rather than building five unrelated classifiers.",
    )
    doc.add_page_break()


def add_document_map(doc: Document) -> None:
    doc.add_heading("Document Map", level=1)
    for item in [
        "Research motivation and problem statement",
        "Research questions, objectives, and expected contributions",
        "Dataset footprint and how each dataset will be used",
        "Data engineering and preprocessing pipeline",
        "Model architecture and training strategy",
        "Experimental setup, metrics, and ablation studies",
        "Risks, ethics, timeline, and expected deliverables",
    ]:
        add_bullet(doc, item)


def add_research_context(doc: Document) -> None:
    doc.add_heading("1. Research Context", level=1)
    doc.add_paragraph(
        "Sign Language Recognition has advanced through deep learning, video transformers, pose estimation, and multimodal representation learning. However, most progress has concentrated on high-resource sign languages such as American Sign Language, Chinese Sign Language, British Sign Language, and German Sign Language. African sign languages remain underrepresented, even though they are essential for accessible communication, education, healthcare, and digital inclusion."
    )
    doc.add_paragraph(
        "The central problem is that most available African sign-language datasets are small, scattered, differently annotated, and collected under different recording conditions. A model trained on one dataset often learns dataset-specific visual patterns instead of general sign representations. This research therefore treats dataset harmonization and benchmark design as part of the scientific contribution."
    )
    add_callout(
        doc,
        "Main idea",
        "Instead of training one isolated model per language, this research will train one shared encoder with language-aware and task-aware heads. The shared encoder should learn common visual, temporal, and kinematic structures while still allowing language-specific variation.",
    )


def add_questions(doc: Document) -> None:
    doc.add_heading("2. Research Aim, Questions, and Contributions", level=1)
    doc.add_heading("2.1 Aim", level=2)
    doc.add_paragraph(
        "To design, train, and evaluate a multilingual African sign-language encoder that learns transferable representations from mixed image, word-level video, sentence-level video, and pose/landmark datasets."
    )
    doc.add_heading("2.2 Research Questions", level=2)
    questions = [
        "Can one shared encoder outperform separate monolingual baselines for low-resource African sign-language recognition?",
        "How much do pose landmarks improve robustness compared with RGB-only models?",
        "Can sentence-level datasets improve word-level sign representations through progressive or multi-task training?",
        "How well does the model transfer to languages or datasets with fewer samples?",
        "What benchmark protocol is fair when datasets differ by language, domain, signer diversity, and recording condition?",
    ]
    for q in questions:
        add_number(doc, q)
    doc.add_heading("2.3 Expected Contributions", level=2)
    for item in [
        "A unified metadata and preprocessing pipeline for African sign-language datasets.",
        "A multilingual benchmark split strategy for images, isolated word videos, sentence videos, and landmarks.",
        "A shared multimodal encoder for RGB and pose-based sign representation learning.",
        "Baseline comparisons between monolingual models, multilingual shared encoders, RGB-only models, pose-only models, and fused models.",
        "A clear research protocol that can be reproduced on local compute, Colab, or PSC.",
    ]:
        add_bullet(doc, item)


def add_literature_review(doc: Document) -> None:
    doc.add_heading("3. Related Work and Literature Review", level=1)
    doc.add_paragraph(
        "The literature shows that modern sign-language recognition is moving toward transformer-based video encoders, pose/landmark modeling, multimodal fusion, and multilingual transfer learning. However, most mature systems and benchmarks remain concentrated around high-resource sign languages. African sign-language research is growing, but resources are still scattered across small language-specific datasets, translation resources, and domain-specific corpora."
    )
    add_callout(
        doc,
        "Literature-review position",
        "This project sits at the intersection of low-resource African language technology, sign-language recognition, multimodal representation learning, and multilingual transfer. The key research gap is the absence of a unified, reproducible, multimodal encoder benchmark across multiple African sign languages.",
    )

    doc.add_heading("3.1 African Sign-Language Datasets and Systems", level=2)
    add_table(
        doc,
        ["Work / resource", "Link", "Relevance to this project"],
        [
            [
                "CASL-W60: Central African Sign Language word-level dataset",
                "https://www.sciencedirect.com/science/article/pii/S2352340925005177",
                "Directly supports the Central African Sign Language component. It provides word-level signs and landmark/video resources for isolated recognition.",
            ],
            [
                "Ghanaian Sign Language Lexicon / OpenPose resources",
                "https://zenodo.org/records/4533753",
                "Useful for the Ghanaian pose stream and landmark-based representation learning.",
            ],
            [
                "SignTalk-GH: Ghanaian healthcare-domain sign-language data",
                "https://www.nature.com/articles/s41598-026-43478-9",
                "Supports sentence-level Ghanaian Sign Language modeling, especially for healthcare-domain continuous signing.",
            ],
            [
                "AfriSign: African sign-language machine translation resources",
                "https://link.springer.com/article/10.1007/s44163-025-00227-7",
                "Highly relevant multilingual African sign-language work. Supports the argument for cross-lingual transfer and multilingual modeling.",
            ],
            [
                "Sign-to-Speech for Nigerian Sign Language",
                "https://arxiv.org/abs/2111.00995",
                "Relevant Nigerian Sign Language prior work and useful for motivating NSL as an underrepresented target language.",
            ],
            [
                "Kenyan Sign Language Dataset for Deaf Learners",
                "https://arxiv.org/abs/2410.18295",
                "Useful for the Kenyan Sign Language data-curation and low-resource dataset-building discussion.",
            ],
        ],
    )

    doc.add_heading("3.2 General Sign-Language Recognition and Translation Surveys", level=2)
    add_table(
        doc,
        ["Work", "Link", "Use in the literature review"],
        [
            [
                "Recent advances and challenges in sign-language recognition systems",
                "https://link.springer.com/article/10.1007/s44163-025-00629-7",
                "Provides broad context on SLR modalities, signer variability, datasets, real-time systems, and methodological challenges.",
            ],
            [
                "Sign Language Recognition and Translation for Low-Resource Languages: Challenges and Pathways Forward",
                "https://arxiv.org/abs/2605.12096",
                "Strengthens the low-resource framing and supports privacy-aware, pose-based, and community-centered approaches.",
            ],
            [
                "Sign Language Translation: A Survey of Approaches and Techniques",
                "https://www.mdpi.com/2079-9292/12/12/2678",
                "Useful for explaining isolated recognition, continuous recognition, sign-to-gloss, and sign-to-text translation pipelines.",
            ],
        ],
    )

    doc.add_heading("3.3 Transformer-Based Sign-Language Modeling", level=2)
    add_table(
        doc,
        ["Work", "Link", "Relevance"],
        [
            [
                "Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation",
                "https://openaccess.thecvf.com/content_CVPR_2020/html/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.html",
                "Foundational reference for transformer-based sequence modeling, CTC recognition, and translation-style training.",
            ],
            [
                "MLSLT: Towards Multilingual Sign Language Translation",
                "https://openaccess.thecvf.com/content/CVPR2022/papers/Yin_MLSLT_Towards_Multilingual_Sign_Language_Translation_CVPR_2022_paper.pdf",
                "Directly supports the multilingual sign-language modeling direction and the use of shared multilingual encoders.",
            ],
            [
                "YouTube-SL-25: Multilingual sign-language corpus",
                "https://huggingface.co/papers/2407.11144",
                "Supports large-scale multilingual sign-language learning and transfer to low-resource sign languages.",
            ],
            [
                "RWTH-PHOENIX-Weather 2014T",
                "https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/",
                "Standard continuous sign-language recognition and translation benchmark. Useful as a non-African reference dataset.",
            ],
        ],
    )

    doc.add_heading("3.4 Pose-Based and Landmark-Based Recognition", level=2)
    add_table(
        doc,
        ["Work", "Link", "Relevance"],
        [
            [
                "Pose-based Sign Language Recognition using GCN and BERT",
                "https://arxiv.org/abs/2012.00781",
                "Supports the proposed pose branch using graph and transformer-style temporal modeling over landmarks.",
            ],
            [
                "BEST: BERT Pre-training for Sign Language Recognition with Coupling Tokenization",
                "https://ojs.aaai.org/index.php/AAAI/article/view/25470",
                "Supports self-supervised or token-based pretraining for pose/hand-body representations.",
            ],
            [
                "SignGraph: Pose-Based Graph Convolution for Sign Language Recognition",
                "https://research.monash.edu/en/publications/signgraph-an-efficient-and-accurate-pose-based-graph-convolution-/",
                "Useful for lightweight pose-only baselines and efficient graph-based recognition.",
            ],
        ],
    )

    doc.add_heading("3.5 Video Transformers and Self-Supervised Pretraining", level=2)
    add_table(
        doc,
        ["Work", "Link", "Relevance"],
        [
            [
                "VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training",
                "https://huggingface.co/papers/2203.12602",
                "Supports masked video pretraining, especially useful for low-resource and mixed-supervision sign data.",
            ],
            [
                "Video Swin Transformer",
                "https://arxiv.org/abs/2106.13230",
                "Candidate RGB video backbone for spatiotemporal feature extraction.",
            ],
            [
                "WLASL: A large-scale dataset for word-level American Sign Language",
                "https://huggingface.co/papers/1910.11006",
                "Useful as a non-African pretraining or comparison benchmark for isolated sign recognition.",
            ],
        ],
    )

    doc.add_heading("3.6 Identified Research Gap", level=2)
    doc.add_paragraph(
        "Existing work demonstrates strong progress in transformer-based SLR, pose-based modeling, and sign-language translation. However, African sign languages remain fragmented across datasets with different annotation standards, domains, modalities, and signer populations. There is still no widely adopted benchmark that unifies Central African, Ghanaian, Kenyan, South African, and Nigerian sign-language resources under one multilingual RGB-pose encoder."
    )
    doc.add_paragraph(
        "This research addresses that gap by treating dataset harmonization, preprocessing, benchmark design, and multilingual representation learning as one coherent research pipeline."
    )


def add_dataset_section(doc: Document) -> None:
    counts = load_manifest_counts()
    doc.add_heading("4. Dataset Footprint", level=1)
    doc.add_paragraph(
        "The datasets will not be mixed blindly. Raw files remain in source-specific folders, while a global JSON manifest records the meaning of every sample. This preserves provenance and prevents accidental leakage between languages, datasets, or signers."
    )
    add_table(
        doc,
        ["Language / resource", "Dataset", "Level", "Modality", "Planned use", "Notes"],
        [
            ["Central African Sign Language", "CASL-W60", "Word", "Video/image/landmark", "Core target dataset for isolated sign recognition", "Metadata inventory currently lists about 5,891 files and 13.57 GB."],
            ["Kenyan Sign Language", "eKitabu KSL videos", "Word", "Video", "Core word-level training and evaluation", "Metadata inventory lists about 2,239 files and 13.66 GB."],
            ["Kenyan Sign Language", "Task Mate KSL classification", "Image", "Image", "Static visual pretraining and image-level baseline", "Metadata inventory lists about 8,928 files and 1.10 GB."],
            ["Kenyan Sign Language", "KSL hand landmarks", "Word/pose", "Landmark", "Pose stream training and RGB-pose alignment", "Metadata inventory lists about 1,636 files and 0.05 GB."],
            ["Kenyan Sign Language", "KSLC dataset", "Image", "Image", "Image-level pretraining and class harmonization", "Metadata inventory lists about 8,931 files and 1.10 GB."],
            ["Ghanaian Sign Language", "SignTalk-Ghana", "Sentence", "Video", "Sentence-level modeling and healthcare-domain sequence learning", "Metadata inventory lists about 9,880 files and 21.56 GB."],
            ["Ghanaian Sign Language", "GhSL word videos", "Word", "Video", "Core word-level training after API retry", "Metadata listing hit Kaggle rate limit and should be retried."],
            ["Ghanaian Sign Language", "GSL image dataset", "Image", "Image", "Image-level pretraining after API retry", "Metadata listing hit Kaggle rate limit and should be retried."],
            ["Ghanaian Sign Language", "Zenodo GSL lexicon/OpenPose", "Word", "Landmark/archive", "Pose pretraining and lexicon-level representation learning", "Remote archive listed at about 1.08 GB."],
            ["South African Sign Language", "SASL place-name signs", "Word", "Video", "Core SASL word-level inclusion", "Metadata inventory lists 280 MP4 videos plus one spreadsheet, about 2.61 GB."],
            ["Nigerian Sign Language", "Lanfrica Nigerian SL", "Image/text", "Image/metadata", "Nigerian target resource; requires inspection because API exposes mostly XML/control files", "Hugging Face metadata listing is available."],
            ["Multilingual African", "AfriSign", "Sentence", "Video generation/code resources", "Sentence-level multilingual reference and possible data-generation pipeline", "Use carefully; inspect actual media availability."],
            ["Multilingual/global", "Sign-Bibles", "Sentence/pretraining", "Tar shards/video/pose", "Optional pretraining only; not core download", "Very large: about 1.47 TB listed. Use streaming or selective shards only."],
        ],
    )
    doc.add_heading("4.1 Current Remote Manifest Status", level=2)
    add_table(
        doc,
        ["Manifest", "Current status"],
        [
            ["Remote inventory", counts["remote_inventory"]],
            ["Unified image manifest", counts["unified_images"]],
            ["Remote word-video references", counts["remote_word_videos"]],
            ["Remote sentence-video references", counts["remote_sentence_videos"]],
            ["Remote landmark references", counts["remote_landmarks"]],
            ["Remote all-sample references", counts["remote_all_samples"]],
        ],
    )
    doc.add_paragraph(
        "The current inventory is metadata-only. It lists files and sizes using APIs without downloading heavy media. This is intentional: it allows subset planning, storage estimates, and ethics/license review before large compute is used."
    )
    doc.add_heading("4.2 Dataset Inclusion Rules", level=2)
    for item in [
        "Core African target datasets are used for the main benchmark.",
        "Non-African datasets such as PHOENIX, WLASL, AUTSL, or CSL may be used only for pretraining or comparison, not as evidence of African-language performance.",
        "Sensor or dataglove datasets should not be used in the main model because their modality does not match RGB/pose video.",
        "YouTube resources should be treated as potential supplementary collection sources only after checking permission, licensing, and annotation quality.",
    ]:
        add_bullet(doc, item)


def add_data_pipeline(doc: Document) -> None:
    doc.add_heading("5. Data Engineering and Preprocessing Pipeline", level=1)
    doc.add_heading("5.1 Data Organization Principle", level=2)
    doc.add_paragraph(
        "The project uses a manifest-first data strategy. Raw datasets remain separate, while global JSON files describe each sample. This avoids losing provenance and makes it possible to train across datasets without physically mixing all files into one folder."
    )
    add_table(
        doc,
        ["JSON field", "Meaning"],
        [
            ["sample_id", "Stable unique identifier for each sample."],
            ["file_path / remote_url", "Local path if downloaded, or remote reference if only inventoried."],
            ["language / language_code", "Named sign language and compact code."],
            ["country", "Country or regional origin associated with the dataset."],
            ["modality", "Image, video, landmark, text, or archive."],
            ["level", "Image, word, sentence, or landmark level."],
            ["task", "Static sign recognition, isolated word recognition, sequence understanding, or representation learning."],
            ["label / label_type", "Gloss, class, translation, gloss sequence, or weak label."],
            ["source_dataset / source_url", "Dataset provenance for citation and reproducibility."],
            ["domain", "General, healthcare, place names, bible/religious, lexicon, etc."],
            ["signer_id", "Signer identifier if available; needed for signer-independent evaluation."],
            ["split", "Train, validation, or test split after split generation."],
            ["license", "Dataset license or access restriction."],
        ],
    )
    doc.add_heading("5.2 Step-by-Step Processing", level=2)
    steps = [
        "Create a remote inventory using APIs before downloading heavy files.",
        "Review file counts, sizes, modalities, licenses, and access restrictions.",
        "Download a small pilot subset per dataset to inspect folder structure and labels.",
        "Write dataset-specific parsers where folder names or metadata files encode labels differently.",
        "Generate global manifests: images.json, word_videos.json, sentence_videos.json, landmarks.json, and all_samples.json.",
        "Normalize labels into a shared vocabulary table while preserving source labels.",
        "Extract or align pose landmarks for every usable video frame.",
        "Create signer-independent train/validation/test splits wherever signer IDs are known.",
        "Run quality checks for missing labels, corrupted media, duplicate files, short videos, extreme resolutions, and inconsistent frame rates.",
        "Freeze a benchmark version so experiments are reproducible.",
    ]
    for s in steps:
        add_number(doc, s)
    doc.add_heading("5.3 Video Preprocessing", level=2)
    for item in [
        "Decode videos with a stable tool such as Decord or OpenCV.",
        "Sample a fixed number of frames per clip for word-level recognition, for example 16, 32, or 64 frames.",
        "For sentence-level videos, keep temporal order and use either sliding windows or variable-length batching.",
        "Resize RGB frames to a consistent resolution such as 224 x 224.",
        "Normalize pixel values using ImageNet or video-backbone statistics.",
        "Preserve original frame rate, duration, and number of frames in metadata.",
    ]:
        add_bullet(doc, item)
    doc.add_heading("5.4 Pose and Landmark Preprocessing", level=2)
    for item in [
        "Extract hand, body, and face landmarks using MediaPipe, OpenPose, MMPose, or an equivalent pose estimator.",
        "Represent each video as T x J x C, where T is time, J is number of joints, and C is coordinate dimension.",
        "Normalize landmarks by body scale and center them around a stable reference point such as shoulders or torso.",
        "Interpolate short missing landmark sequences and flag severe pose extraction failures.",
        "Synchronize pose frame t with RGB frame t.",
        "Store extracted pose files separately and reference them in the manifest.",
    ]:
        add_bullet(doc, item)
    doc.add_heading("5.5 Augmentation", level=2)
    add_table(
        doc,
        ["Data type", "Augmentations"],
        [
            ["Images", "Random crop, horizontal/brightness/contrast jitter where linguistically safe, background variation, blur/noise robustness."],
            ["Word videos", "Temporal crop, frame dropping, mild speed perturbation, brightness/contrast changes, background perturbation."],
            ["Sentence videos", "Window sampling, variable-length padding, temporal masking, weak-label handling."],
            ["Pose landmarks", "Coordinate jitter, temporal masking, normalization, scale variation, missing-joint masking."],
        ],
    )


def add_model_training(doc: Document) -> None:
    doc.add_heading("6. Model and Training Plan", level=1)
    doc.add_heading("6.1 Model Architecture", level=2)
    doc.add_paragraph(
        "The proposed system is a two-stream multimodal encoder. One branch processes RGB frames, while the second branch processes pose or landmark sequences. The outputs are fused into one sign representation used by task-specific heads."
    )
    add_table(
        doc,
        ["Component", "Recommended choices", "Purpose"],
        [
            ["RGB encoder", "VideoMAE, MViT, TimeSformer, Swin Transformer, or a lightweight CNN+Transformer baseline", "Capture hand appearance, facial cues, body posture, and motion."],
            ["Pose encoder", "BiLSTM, Temporal CNN, ST-GCN, GCN, or Transformer encoder", "Capture skeletal structure and movement patterns."],
            ["Fusion module", "Concatenation baseline, gated fusion, late fusion, or cross-attention", "Combine RGB and pose features."],
            ["Language conditioning", "Language embedding or language-specific adapters", "Allow shared learning while preserving language-specific variation."],
            ["Task heads", "Image classifier, word classifier, CTC sequence head, optional seq2seq decoder", "Support mixed supervision levels."],
        ],
    )
    doc.add_heading("6.2 Progressive Training Schedule", level=2)
    add_table(
        doc,
        ["Stage", "Data", "Task", "Loss", "Expected outcome"],
        [
            ["Stage 0: Optional self-supervised pretraining", "Unlabeled or weakly labeled videos and pose", "Masked video modeling, temporal prediction, RGB-pose contrastive alignment", "Reconstruction or contrastive loss", "General visual-motion representation before supervised training."],
            ["Stage 1: Image/static pretraining", "Image datasets and sampled video frames", "Static sign/image classification or masked image modeling", "Cross-entropy or reconstruction loss", "Stabilize the RGB encoder."],
            ["Stage 2: Word-level training", "Isolated sign videos from CASL, KSL, GhSL, SASL, NSL where available", "Single-label sign/gloss classification", "Cross-entropy", "Main recognition benchmark and strong sign embeddings."],
            ["Stage 3: Sentence-level training", "Continuous/sentence datasets such as SignTalk-Ghana and AfriSign", "Gloss sequence prediction or translation-style sequence learning", "CTC or seq2seq cross-entropy", "Learn temporal context and longer sign structure."],
            ["Stage 4: Joint multi-task training", "Mixed image, word, sentence, and pose batches", "Task-specific prediction with shared encoder", "Weighted multi-task loss", "One encoder that benefits from all supervision types."],
            ["Stage 5: Multilingual fine-tuning", "All selected African target languages", "Language-aware recognition and transfer learning", "Task loss plus optional alignment loss", "Final multilingual African sign-language encoder."],
        ],
    )
    doc.add_heading("6.3 Multi-Task Loss", level=2)
    doc.add_paragraph(
        "The final training objective can be written as: L_total = lambda_img L_img + lambda_word L_word + lambda_sent L_sentence + lambda_align L_align. Not every batch uses every loss. The training loop selects the loss according to the sample task."
    )
    doc.add_heading("6.4 Batch Mixing Strategy", level=2)
    for item in [
        "Do not randomly mix all data without task control.",
        "Use structured batches: for example, 60% word-level, 20% image-level, 20% sentence-level during joint training.",
        "Apply dataset balancing so large datasets do not dominate smaller languages.",
        "Use language-balanced sampling for multilingual experiments.",
        "Track dataset_id and language_id during training so performance can be reported per dataset and per language.",
    ]:
        add_bullet(doc, item)


def add_experiments(doc: Document) -> None:
    doc.add_heading("7. Experimental Setup", level=1)
    doc.add_heading("7.1 Baselines", level=2)
    add_table(
        doc,
        ["Experiment", "Description", "Purpose"],
        [
            ["Monolingual baseline", "Train one model per language.", "Shows how each dataset performs without multilingual transfer."],
            ["Pooled multilingual baseline", "Train one shared model on all languages without language conditioning.", "Tests whether simple pooling helps or hurts."],
            ["Language-aware multilingual model", "Shared encoder plus language embedding or language-specific heads.", "Main proposed approach."],
            ["RGB-only model", "Use only video/image frames.", "Quantifies appearance-stream contribution."],
            ["Pose-only model", "Use only landmarks.", "Quantifies pose-stream contribution and privacy-friendly performance."],
            ["RGB+pose fusion model", "Combine both streams.", "Tests whether multimodal fusion improves robustness."],
        ],
    )
    doc.add_heading("7.2 Main Experiments", level=2)
    for item in [
        "Experiment 1: Establish single-language baselines for each target language.",
        "Experiment 2: Train one multilingual encoder across all available African target languages.",
        "Experiment 3: Compare RGB-only, pose-only, and RGB+pose fusion.",
        "Experiment 4: Perform leave-one-language-out transfer, training on four languages and testing/fine-tuning on the fifth.",
        "Experiment 5: Evaluate few-shot adaptation with 1, 5, 10, and 20 examples per class where possible.",
        "Experiment 6: Test whether sentence-level pretraining improves word-level recognition.",
        "Experiment 7: Conduct ablations on fusion type, language embeddings, sampling strategy, and pretraining.",
    ]:
        add_bullet(doc, item)
    doc.add_heading("7.3 Metrics", level=2)
    add_table(
        doc,
        ["Metric", "Use"],
        [
            ["Top-1 accuracy", "Primary word-level recognition result."],
            ["Top-5 accuracy", "Useful when classes are visually similar."],
            ["Macro-F1", "Important for class imbalance and low-resource languages."],
            ["Precision and recall", "Diagnose false positives and false negatives."],
            ["Signer-independent accuracy", "Tests generalization to unseen signers."],
            ["Cross-language transfer accuracy", "Measures multilingual representation quality."],
            ["Few-shot adaptation accuracy", "Measures usefulness for low-resource new languages."],
            ["Inference speed and parameter count", "Measures deployment feasibility."],
        ],
    )
    doc.add_heading("7.4 Split Protocol", level=2)
    for item in [
        "Prefer signer-independent splits when signer IDs are available.",
        "If signer IDs are missing, first report dataset-provided splits, then create a conservative random split and label it clearly as weaker.",
        "Avoid putting near-duplicate videos or frames from the same original clip into both train and test.",
        "Keep a frozen benchmark split file so every experiment uses the same train, validation, and test partitions.",
        "Report results per language, per dataset, and overall; do not hide weak languages behind an average.",
    ]:
        add_bullet(doc, item)


def add_implementation(doc: Document) -> None:
    doc.add_heading("8. Implementation Plan", level=1)
    add_table(
        doc,
        ["Phase", "Concrete tasks", "Output"],
        [
            ["Phase 1: Dataset inventory", "Use Kaggle, Hugging Face, Zenodo, Figshare, and GitHub APIs to list files and sizes without heavy downloads.", "Remote inventory JSON files."],
            ["Phase 2: Pilot download", "Download a tiny subset from each dataset to inspect labels, folders, formats, and corruption.", "Dataset-specific parser notes."],
            ["Phase 3: Manifest construction", "Create global JSON manifests for images, word videos, sentence videos, and landmarks.", "Clean benchmark metadata."],
            ["Phase 4: Preprocessing", "Decode videos, sample frames, extract pose, normalize landmarks, and build split files.", "Processed RGB/pose references."],
            ["Phase 5: Baseline training", "Train monolingual RGB-only and pose-only baselines.", "Baseline metrics."],
            ["Phase 6: Multilingual encoder", "Train shared encoder with language-aware heads and fusion.", "Main model results."],
            ["Phase 7: Analysis", "Run ablations, transfer experiments, confusion matrices, and error analysis.", "Paper-ready tables and figures."],
            ["Phase 8: Packaging", "Prepare reproducible code, dataset cards, model cards, and thesis/paper text.", "Research artifacts for supervisor and publication."],
        ],
    )
    doc.add_heading("8.1 Suggested Tools", level=2)
    add_table(
        doc,
        ["Area", "Tools"],
        [
            ["Data APIs", "Kaggle API, Hugging Face Hub, Zenodo API, Figshare API, GitHub API"],
            ["Video processing", "Decord, OpenCV, PyTorchVideo"],
            ["Pose extraction", "MediaPipe, OpenPose, MMPose"],
            ["Deep learning", "PyTorch, TorchVision, Hugging Face Transformers, PyTorch Lightning"],
            ["Experiment tracking", "Weights & Biases, TensorBoard, CSV/JSON logs"],
            ["Annotation/cleaning", "Label Studio, CVAT, spreadsheet review, custom manifest validators"],
            ["Compute", "Local machine for metadata and smoke tests; Colab/PSC for GPU training"],
        ],
    )


def add_risks_ethics_timeline(doc: Document) -> None:
    doc.add_heading("9. Risks, Ethics, and Controls", level=1)
    add_table(
        doc,
        ["Risk", "Why it matters", "Control"],
        [
            ["Dataset imbalance", "Large datasets can dominate smaller languages.", "Use language-balanced and dataset-balanced sampling."],
            ["Dataset leakage", "Same signer or duplicate clip in train/test inflates accuracy.", "Use signer-independent splits and duplicate checks."],
            ["Domain bias", "Healthcare, bible, place-name, and general datasets differ strongly.", "Report per-domain and per-dataset results."],
            ["Annotation inconsistency", "Same English gloss may not mean the same sign across languages.", "Preserve source labels and create a harmonized label map carefully."],
            ["Pose extraction failure", "Poor landmarks can damage the pose stream.", "Track pose confidence, mask missing joints, and keep RGB-only fallback."],
            ["Licensing and consent", "Some datasets may restrict redistribution or community use.", "Respect licenses, avoid unauthorized YouTube scraping, and document access restrictions."],
            ["Community exclusion", "Research should not treat deaf communities only as data sources.", "Seek community consultation and inclusive annotation practices where possible."],
        ],
    )
    doc.add_heading("10. Proposed Timeline", level=1)
    add_table(
        doc,
        ["Period", "Milestone"],
        [
            ["Weeks 1-2", "Finalize dataset registry, retry rate-limited inventories, inspect licenses, and select pilot subsets."],
            ["Weeks 3-4", "Download pilot subsets, write dataset-specific parsers, validate manifests, and create benchmark splits."],
            ["Weeks 5-6", "Implement video preprocessing, pose extraction, and small dataloaders."],
            ["Weeks 7-8", "Train monolingual baselines and RGB-only/pose-only baselines."],
            ["Weeks 9-10", "Train first multilingual shared encoder and evaluate per language."],
            ["Weeks 11-12", "Run ablations, transfer experiments, and sentence-level pretraining tests."],
            ["Weeks 13-14", "Prepare analysis, figures, error cases, and supervisor/paper draft."],
        ],
    )
    doc.add_heading("11. Final Research Direction", level=1)
    add_callout(
        doc,
        "Recommended core focus",
        "Learning transferable multimodal representations across low-resource African sign languages using a multilingual RGB-plus-pose transformer encoder.",
    )
    doc.add_paragraph(
        "The strongest contribution is not only achieving a target accuracy such as 65%. The stronger research footprint is the creation of a reproducible multilingual African sign-language benchmark, a clean preprocessing pipeline, and evidence that a shared encoder transfers knowledge across low-resource African sign languages."
    )


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = setup_document()
    add_cover(doc)
    add_document_map(doc)
    add_research_context(doc)
    add_questions(doc)
    add_literature_review(doc)
    add_dataset_section(doc)
    add_data_pipeline(doc)
    add_model_training(doc)
    add_experiments(doc)
    add_implementation(doc)
    add_risks_ethics_timeline(doc)
    doc.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    build()
