"""Multilingual 2-Page Radiology PDF Report Generator using fpdf2 + HarfBuzz shaping."""

import io
import os
from fpdf import FPDF
from PIL import Image as PILImage
from localization import get_locale, normalize_lang

FONT_ARIAL_REG = r"C:\Windows\Fonts\arial.ttf"
FONT_ARIAL_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
FONT_NIRMALA = r"C:\Windows\Fonts\Nirmala.ttc"


class RadiologyPDF(FPDF):
    """Custom 2-page A4 PDF with Unicode HarfBuzz shaping and localized footer."""

    def __init__(self, locale_strings, report_id, report_dt, lang_code):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.L = locale_strings
        self.report_id = report_id
        self.report_dt = report_dt
        self.lang_code = lang_code
        self.is_rtl = lang_code == "ur"
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(14, 12, 14)

        self.use_unicode_fonts = False
        if os.path.exists(FONT_ARIAL_REG) and os.path.exists(FONT_ARIAL_BOLD):
            self.add_font("UniSans", "", FONT_ARIAL_REG)
            self.add_font("UniSans", "B", FONT_ARIAL_BOLD)
            self.use_unicode_fonts = True
            if os.path.exists(FONT_NIRMALA):
                self.add_font("IndicSans", "", FONT_NIRMALA)
                self.set_fallback_fonts(["IndicSans"])
        self.set_text_shaping(True)

    def set_body_font(self, bold=False, size=9.2):
        if self.use_unicode_fonts:
            self.set_font("UniSans", "B" if bold else "", size)
        else:
            self.set_font("Helvetica", "B" if bold else "", size)

    def footer(self):
        self.set_y(-11)
        self.set_body_font(bold=False, size=7.8)
        self.set_text_color(100, 116, 139)
        left_txt = self.L["footer_tpl"].format(rid=self.report_id, dt=self.report_dt)
        right_txt = self.L["page_tpl"].format(p=self.page_no(), total=2)
        self.cell(self.epw * 0.75, 5, left_txt, align="L")
        self.cell(self.epw * 0.25, 5, right_txt, align="R")


def _clean_text(value, default):
    txt = (value or "").strip()
    return txt if txt else default


def _prepare_xray_jpeg(image_bytes):
    with PILImage.open(io.BytesIO(image_bytes)) as img:
        rgb_img = img.convert("RGB")
        w, h = rgb_img.size
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=90)
        buf.seek(0)
    return buf, w, h


def build_radiology_pdf(report_data: dict, image_bytes: bytes) -> bytes:
    """
    Generates a structured, localized 2-page chest X-ray PDF report.
    Supports English, Hindi, Urdu, Norwegian, and Spanish with proper text shaping.
    """
    lang_code = normalize_lang(report_data.get("language", "en"))
    L = get_locale(lang_code)
    report_id = _clean_text(report_data.get("report_id"), L["not_provided"])
    report_dt = _clean_text(report_data.get("report_datetime"), L["not_provided"])

    pdf = RadiologyPDF(L, report_id, report_dt, lang_code)
    align_prose = "R" if pdf.is_rtl else "L"

    centre = report_data.get("diagnostic_centre", {})
    patient = report_data.get("patient", {})
    exam = report_data.get("examination", {})
    rad = report_data.get("radiologist", {})

    centre_name = _clean_text(centre.get("name"), L["centre_name"])
    centre_addr = _clean_text(centre.get("address"), L["centre_address"])
    centre_contact = _clean_text(centre.get("contact"), L["not_provided"])

    # ==================== PAGE 1 ====================
    pdf.add_page()
    w = pdf.epw

    # Header banner
    pdf.set_fill_color(15, 76, 129)
    pdf.set_text_color(255, 255, 255)
    header_y = pdf.get_y()
    pdf.rect(pdf.l_margin, header_y, w, 24, style="F")

    pdf.set_xy(pdf.l_margin + 4, header_y + 3)
    pdf.set_body_font(bold=True, size=12.5)
    pdf.cell(w * 0.54, 6, centre_name, align="L")
    pdf.set_body_font(bold=True, size=9.5)
    pdf.cell(w * 0.42, 6, L["report_banner"], align="R", ln=True)

    pdf.set_x(pdf.l_margin + 4)
    pdf.set_body_font(bold=False, size=8.2)
    pdf.set_text_color(226, 232, 240)
    pdf.cell(w * 0.54, 5, f"{L['address_lbl']}: {centre_addr}", align="L")
    pdf.cell(w * 0.42, 5, f"{L['report_id_lbl']}: {report_id}", align="R", ln=True)

    pdf.set_x(pdf.l_margin + 4)
    pdf.cell(w * 0.54, 5, f"{L['contact_lbl']}: {centre_contact}", align="L")
    pdf.cell(w * 0.42, 5, f"{L['report_dt_lbl']}: {report_dt}", align="R", ln=True)

    pdf.set_y(header_y + 27)

    # Simple Words Summary Box
    simple_text = _clean_text(report_data.get("simple_explanation"), L["not_provided"])
    pdf.set_fill_color(255, 248, 231)
    pdf.set_draw_color(217, 130, 43)
    box_start_y = pdf.get_y()
    pdf.set_xy(pdf.l_margin + 3, box_start_y + 2.5)
    pdf.set_body_font(bold=True, size=9.5)
    pdf.set_text_color(154, 77, 0)
    pdf.multi_cell(w - 6, 5.2, L["simple_heading"], align=align_prose)
    pdf.set_x(pdf.l_margin + 3)
    pdf.set_body_font(bold=False, size=9.0)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(w - 6, 5.0, simple_text, align=align_prose)
    box_end_y = pdf.get_y() + 2.5
    # Redraw box border and background cleanly behind? Draw border around already-placed text:
    pdf.rect(pdf.l_margin, box_start_y, w, box_end_y - box_start_y, style="D")
    pdf.set_y(box_end_y + 4)

    # Patient & Examination Grid
    pdf.set_fill_color(238, 245, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_text_color(15, 76, 129)
    pdf.set_body_font(bold=True, size=8.8)
    pdf.cell(w * 0.5, 6.5, f"  {L['patient_sec']}", border=1, fill=True, align=align_prose)
    pdf.cell(w * 0.5, 6.5, f"  {L['exam_sec']}", border=1, fill=True, align=align_prose, ln=True)

    rows = [
        (L["full_name"], _clean_text(patient.get("name"), L["not_provided"]),
         L["modality"], _clean_text(exam.get("modality"), L["modality_val"])),
        (L["dob_age"], f"{_clean_text(patient.get('dob'), L['not_provided'])} ({_clean_text(patient.get('age'), L['not_provided'])})",
         L["view"], _clean_text(exam.get("view"), L["not_specified"])),
        (L["gender_blood"], f"{_clean_text(patient.get('gender'), L['not_provided'])} / {_clean_text(patient.get('blood_group'), L['not_provided'])}",
         L["pipeline"], _clean_text(exam.get("scan_engine"), L["pipeline_val"])),
        (L["phone"], _clean_text(patient.get("phone"), L["not_provided"]),
         L["smoking"], _clean_text(patient.get("smoking_history"), L["not_specified"])),
        (L["email"], _clean_text(patient.get("email"), L["not_provided"]),
         L["allergies"], _clean_text(patient.get("allergies"), L["none_reported"])),
    ]

    for l1, v1, l2, v2 in rows:
        row_h = 6.2
        pdf.set_text_color(71, 85, 105)
        pdf.set_body_font(bold=True, size=8.0)
        pdf.cell(w * 0.19, row_h, f" {l1}", border=1, align="L")
        pdf.set_text_color(30, 41, 59)
        pdf.set_body_font(bold=False, size=8.0)
        pdf.cell(w * 0.31, row_h, f" {v1[:36]}", border=1, align="L")
        pdf.set_text_color(71, 85, 105)
        pdf.set_body_font(bold=True, size=8.0)
        pdf.cell(w * 0.19, row_h, f" {l2}", border=1, align="L")
        pdf.set_text_color(30, 41, 59)
        pdf.set_body_font(bold=False, size=8.0)
        pdf.cell(w * 0.31, row_h, f" {v2[:36]}", border=1, align="L", ln=True)

    pdf.ln(3)

    # Past Health Issues & Certificate
    pdf.set_body_font(bold=True, size=9.6)
    pdf.set_text_color(15, 76, 129)
    pdf.multi_cell(w, 5.5, L["history_sec"], align=align_prose)
    pdf.set_x(pdf.l_margin)
    pdf.set_body_font(bold=False, size=8.8)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(w, 4.8, _clean_text(report_data.get("clinical_history"), L["none_reported"]), align=align_prose)
    pdf.set_x(pdf.l_margin)
    pdf.set_body_font(bold=True, size=8.6)
    pdf.multi_cell(
        w,
        4.8,
        f"{L['cert_lbl']}: {_clean_text(report_data.get('certificate_info'), L['none_attached'])}",
        align=align_prose,
    )
    pdf.ln(2.5)

    # Chest X-Ray Image (scaled to fit remaining Page 1 space)
    pdf.set_body_font(bold=True, size=9.6)
    pdf.set_text_color(15, 76, 129)
    pdf.multi_cell(w, 5.5, L["xray_sec"], align=align_prose)
    pdf.ln(1)

    img_buf, img_w, img_h = _prepare_xray_jpeg(image_bytes)
    remaining_h = max(min(272 - pdf.get_y(), 82), 45)
    max_img_w = w - 8
    scale = min(max_img_w / max(img_w, 1), (remaining_h - 4) / max(img_h, 1))
    draw_w = img_w * scale
    draw_h = img_h * scale

    frame_y = pdf.get_y()
    pdf.set_fill_color(11, 15, 25)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(pdf.l_margin, frame_y, w, draw_h + 4, style="DF")
    img_x = pdf.l_margin + (w - draw_w) / 2.0
    pdf.image(img_buf, x=img_x, y=frame_y + 2, w=draw_w, h=draw_h)

    # ==================== PAGE 2 ====================
    pdf.add_page()

    pdf.set_fill_color(15, 76, 129)
    pdf.set_text_color(255, 255, 255)
    p2_y = pdf.get_y()
    pdf.rect(pdf.l_margin, p2_y, w, 11, style="F")
    pdf.set_xy(pdf.l_margin + 3, p2_y + 2.8)
    pdf.set_body_font(bold=True, size=9.0)
    pdf.cell(w * 0.62, 5.5, L["page2_banner"], align="L")
    pdf.set_body_font(bold=False, size=8.2)
    pdf.cell(w * 0.34, 5.5, f"{report_id}", align="R", ln=True)
    pdf.set_y(p2_y + 14)

    def _write_clinical_section(heading, content):
        pdf.set_x(pdf.l_margin)
        pdf.set_body_font(bold=True, size=10.0)
        pdf.set_text_color(15, 76, 129)
        pdf.multi_cell(w, 5.8, heading, align=align_prose)
        pdf.set_x(pdf.l_margin)
        pdf.set_body_font(bold=False, size=9.0)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(w, 4.9, content, align=align_prose)
        pdf.ln(3)

    _write_clinical_section(
        L["findings_sec"],
        _clean_text(report_data.get("findings"), L["not_provided"]),
    )
    _write_clinical_section(
        L["impression_sec"],
        _clean_text(report_data.get("impression"), L["not_provided"]),
    )
    _write_clinical_section(
        L["recommendations_sec"],
        _clean_text(report_data.get("recommendations"), L["fallback_rec"]),
    )

    # Radiologist Details & Signature Verification Block
    if pdf.get_y() > 230:
        pdf.set_y(230)
    else:
        pdf.ln(3)

    pdf.set_fill_color(238, 245, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_text_color(15, 76, 129)
    pdf.set_body_font(bold=True, size=8.8)
    pdf.cell(w * 0.5, 6.5, f"  {L['rad_sec']}", border=1, fill=True, align=align_prose)
    pdf.cell(w * 0.5, 6.5, f"  {L['sig_sec']}", border=1, fill=True, align=align_prose, ln=True)

    rad_name = _clean_text(rad.get("name"), L["rad_authority_val"])
    rad_qual = _clean_text(rad.get("qualification"), L["rad_qual_val"])
    ver_status = _clean_text(rad.get("verification_status"), L["ver_status_val"])

    sig_y = pdf.get_y()
    sig_h = 24
    pdf.rect(pdf.l_margin, sig_y, w * 0.5, sig_h, style="D")
    pdf.rect(pdf.l_margin + w * 0.5, sig_y, w * 0.5, sig_h, style="D")

    pdf.set_text_color(30, 41, 59)
    pdf.set_body_font(bold=False, size=8.3)
    pdf.set_xy(pdf.l_margin + 2.5, sig_y + 2.5)
    pdf.multi_cell(
        w * 0.5 - 5,
        4.8,
        f"{L['rad_authority_lbl']}: {rad_name}\n"
        f"{L['rad_qual_lbl']}: {rad_qual}\n"
        f"{L['rad_centre_lbl']}: {centre_name}",
        align=align_prose,
    )

    pdf.set_xy(pdf.l_margin + w * 0.5 + 2.5, sig_y + 2.5)
    pdf.multi_cell(
        w * 0.5 - 5,
        4.8,
        f"{L['ver_status_lbl']}: {ver_status}\n"
        f"{L['report_dt_lbl']}: {report_dt}\n"
        f"{L['sig_line_lbl']}: _______________________",
        align=align_prose,
    )

    pdf.set_y(sig_y + sig_h + 4)
    pdf.set_body_font(bold=False, size=7.8)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(w, 4.2, L["disclaimer"], align=align_prose)

    return bytes(pdf.output())
