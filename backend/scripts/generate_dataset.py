"""
MedCore General Hospital - Synthetic Domain Dataset Generator
=============================================================
Generates 30 original, realistic hospital administration & healthcare policy
documents across:
  - 5 categories
  - 4 file formats (PDF, DOCX, Markdown, CSV)
  - 3 RBAC access roles (public, staff, admin)
  - Explicit versioned / superseded policy pairs (for conflict/outdated testing)
  - Full structured metadata manifest (data/metadata/metadata_manifest.json)

Usage:
    python backend/scripts/generate_dataset.py
"""

from __future__ import annotations

import csv
import json
import os
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = PROJECT_ROOT / "data" / "documents"
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_manifest.json"


# =============================================================================
# 30 ORIGINAL HOSPITAL ADMINISTRATION & HEALTHCARE POLICY DOCUMENTS
# =============================================================================

DOCUMENTS: list[dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # CATEGORY 1: patient_admissions_billing (6 docs: 2 PDF, 1 DOCX, 2 MD, 1 CSV)
    # -------------------------------------------------------------------------
    {
        "doc_id": "MGH-ADM-001",
        "title": "Inpatient Admission and Registration Policy",
        "filename": "inpatient_admission_registration_v2.pdf",
        "category": "patient_admissions_billing",
        "file_format": "pdf",
        "version": "2.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Patient Access Services",
        "summary": "Standard procedures for elective, urgent, and emergency inpatient admissions, ID verification, and insurance pre-authorization.",
        "sections": [
            ("1. Purpose and Scope",
             "This policy establishes standardized intake, identity verification, and bed assignment procedures for all inpatient admissions at MedCore General Hospital. It applies to Patient Access registrars, Emergency Department intake clerks, and Bed Control coordinators."),
            ("2. Identity Verification and Consent",
             "Every patient presenting for planned or urgent admission must present two identifiers: government-issued photo identification and date of birth. Staff must generate a barcode wristband containing full legal name, Medical Record Number (MRN), and date of birth prior to any clinical order. General Consent for Treatment and HIPAA Notice of Privacy Practices acknowledgment must be signed within 2 hours of admission, or by an authorized healthcare proxy if the patient lacks decision-making capacity."),
            ("3. Insurance Verification and Pre-Authorization",
             "For elective inpatient procedures, insurance eligibility and pre-authorization must be verified at least 72 hours prior to the scheduled admission date. Patients without active coverage or with high-deductible plans are referred to Financial Counseling before admission to discuss deposit options or Charity Care screening. Emergency admissions are never delayed for insurance verification in strict compliance with EMTALA."),
            ("4. Bed Assignment and Admission SLAs",
             "Bed Control must assign an appropriate inpatient bed within 60 minutes of an Emergency Department admission order for general medical-surgical floors and within 30 minutes for ICU or Telemetry transfers. If hospital occupancy exceeds 92 percent, the Bed Surge Protocol (MGH-CLN-005) is automatically activated."),
        ],
    },
    {
        "doc_id": "MGH-ADM-002",
        "title": "Visitor Hours and ICU Access Policy (Superseded)",
        "filename": "visitor_hours_icu_policy_v1_outdated.md",
        "category": "patient_admissions_billing",
        "file_format": "md",
        "version": "1.0",
        "effective_date": "2023-04-01",
        "status": "superseded",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Patient Experience",
        "summary": "ARCHIVED 2023 visitor hours policy superseded by version 2.0 (MGH-ADM-003).",
        "sections": [
            ("Notice of Supersession",
             "ARCHIVED POLICY: This version (v1.0, effective 2023-04-01) has been superseded by MGH-ADM-003 (v2.0, effective 2026-01-10). Retained for historical audit only."),
            ("1. General Ward Visiting Hours (2023 Rules)",
             "General medical and surgical wards allow visitors daily from 10:00 AM to 7:00 PM. Only one visitor per patient is permitted at the bedside at any time."),
            ("2. ICU Visiting Hours (2023 Rules)",
             "Intensive Care Unit (ICU) visiting is strictly limited to a single window from 2:00 PM to 4:00 PM daily. Maximum 1 immediate family member per patient, age 18 or older. Visitors must check in at the Main Lobby desk."),
        ],
    },
    {
        "doc_id": "MGH-ADM-003",
        "title": "Visitor Hours and ICU Access Policy",
        "filename": "visitor_hours_icu_policy_v2.md",
        "category": "patient_admissions_billing",
        "file_format": "md",
        "version": "2.0",
        "effective_date": "2026-01-10",
        "status": "active",
        "supersedes": "MGH-ADM-002",
        "access_role": "public",
        "owner_department": "Patient Experience",
        "summary": "Current 2026 hospital-wide visiting hours, ICU visitor allowance, quiet hours, and respiratory season rules.",
        "sections": [
            ("1. Policy Update Summary",
             "This policy (v2.0, effective 2026-01-10) supersedes MGH-ADM-002 (v1.0). All prior 2023 visiting restrictions are retired."),
            ("2. General Medical-Surgical Visiting Hours",
             "General inpatient wards welcome visitors daily from 8:00 AM to 9:00 PM. Up to 2 visitors may be at the bedside simultaneously. One designated adult support person may stay overnight in private rooms with charge nurse approval. Hospital-wide Quiet Hours are observed from 10:00 PM to 6:00 AM."),
            ("3. Intensive Care Unit (ICU) Visiting Rules",
             "ICU visiting hours are open in two daily blocks: 11:00 AM to 1:00 PM and 5:00 PM to 7:00 PM. Up to 2 visitors at a time are permitted for patients age 14 and older. Visitors must obtain a photo badge at the Security Kiosk and perform hand hygiene upon entry and exit. During shift handoff (6:30 AM–7:30 AM and 6:30 PM–7:30 PM), visitors are asked to wait in the ICU Family Lounge."),
            ("4. Respiratory Season and Pediatric Restrictions",
             "During declared Respiratory Virus Season (November 1 through March 31), all visitors in ICU, Oncology, and Neonatal ICU (NICU) must wear a hospital-supplied medical mask. Visitors exhibiting fever, cough, or gastrointestinal symptoms within the past 48 hours are not permitted on clinical units."),
        ],
    },
    {
        "doc_id": "MGH-ADM-004",
        "title": "Patient Discharge, Follow-Up, and Readmission Prevention Policy",
        "filename": "patient_discharge_workflow_v1.docx",
        "category": "patient_admissions_billing",
        "file_format": "docx",
        "version": "1.4",
        "effective_date": "2025-11-15",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Case Management",
        "summary": "Multidisciplinary discharge planning, medication reconciliation, teach-back verification, and 48-hour follow-up calls.",
        "sections": [
            ("1. Discharge Planning Initiation",
             "Discharge planning begins within 24 hours of inpatient admission. Case Management screens every admitted patient using the LACE Readmission Risk Index. Patients scoring 10 or higher are classified as High Risk and assigned a dedicated Transition Navigator."),
            ("2. Medication Reconciliation and After-Visit Summary",
             "Before physical discharge, the attending physician or clinical pharmacist must complete full medication reconciliation comparing pre-admission drugs against newly prescribed discharge medications. The nurse reviews the printed After-Visit Summary (AVS) using the Teach-Back method to verify patient comprehension of warning symptoms, wound care, and medication schedules."),
            ("3. Discharge Timelines and Post-Discharge Follow-Up",
             "Hospital target discharge time is 11:00 AM on the day of discharge order entry. High-risk patients must receive a follow-up telephone call from a Transition Nurse within 48 hours of discharge and have a confirmed primary care or specialist appointment scheduled within 7 calendar days."),
        ],
    },
    {
        "doc_id": "MGH-ADM-005",
        "title": "Hospital Fee Schedule, Co-Pays, and Financial Assistance Tiers",
        "filename": "hospital_fee_schedule_2026.csv",
        "category": "patient_admissions_billing",
        "file_format": "csv",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Revenue Cycle Management",
        "summary": "Standardized 2026 service fees, self-pay discounts, and Federal Poverty Level (FPL) charity care discount tiers.",
        "csv_headers": ["service_code", "service_name", "department", "standard_charge_usd", "self_pay_discount_pct", "charity_care_eligible", "notes"],
        "csv_rows": [
            ["ADM-101", "Emergency Department Visit Level 3", "Emergency", "850", "40%", "Yes", "EMTALA screening always provided regardless of payment"],
            ["ADM-102", "Emergency Department Visit Level 5 (Critical)", "Emergency", "2400", "40%", "Yes", "Includes trauma bay stabilization"],
            ["ADM-201", "General Med-Surg Inpatient Room (Per Day)", "Inpatient", "1950", "35%", "Yes", "Private room standard; meals and nursing included"],
            ["ADM-202", "Intensive Care Unit Bed (Per Day)", "ICU", "5200", "35%", "Yes", "Continuous hemodynamic monitoring included"],
            ["ADM-301", "Outpatient Specialist Consultation", "Outpatient", "275", "30%", "Yes", "Co-pay collected at registration unless waived"],
            ["ADM-401", "Diagnostic Chest X-Ray (2 Views)", "Radiology", "320", "45%", "Yes", "Radiologist interpretation billed jointly"],
            ["ADM-402", "Brain MRI Without Contrast", "Radiology", "1850", "45%", "Yes", "Requires 72-hour insurance pre-authorization for elective"],
            ["ADM-501", "Comprehensive Metabolic Panel (CMP)", "Laboratory", "145", "50%", "Yes", "Turnaround time 4 hours routine; 45 minutes STAT"],
            ["ADM-601", "Financial Assistance Tier A (<=200% FPL)", "Billing", "0", "100%", "Yes", "100% charity care write-off on medically necessary services"],
            ["ADM-602", "Financial Assistance Tier B (201%-300% FPL)", "Billing", "0", "75%", "Yes", "75% balance reduction; interest-free 24-month payment plan"],
            ["ADM-603", "Financial Assistance Tier C (301%-400% FPL)", "Billing", "0", "50%", "Yes", "50% balance reduction; interest-free 18-month payment plan"],
        ],
    },
    {
        "doc_id": "MGH-ADM-006",
        "title": "Uncompensated Care and VIP Billing Waiver Authority (Restricted)",
        "filename": "vip_billing_waiver_authority_restricted.pdf",
        "category": "patient_admissions_billing",
        "file_format": "pdf",
        "version": "1.2",
        "effective_date": "2026-01-15",
        "status": "active",
        "supersedes": None,
        "access_role": "admin",
        "owner_department": "Chief Financial Officer Office",
        "summary": "RESTRICTED executive guidelines for discretionary billing write-offs, VIP courtesy waivers, and bad-debt settlement thresholds.",
        "sections": [
            ("1. Confidentiality Classification",
             "RESTRICTED — ADMIN ACCESS ONLY. This policy governs internal executive write-off limits and must not be disclosed to patients or non-executive staff."),
            ("2. Discretionary Write-Off Approval Tiers",
             "Revenue Cycle Directors may approve administrative adjustments up to $5,000 per encounter for documented hospital billing errors. Adjustments between $5,001 and $25,000 require Chief Financial Officer (CFO) electronic sign-off using ERP reason code WAIV-CFO-26. Any adjustment exceeding $25,000 requires joint approval of the CFO and Chief Executive Officer (CEO) and quarterly disclosure to the Finance Committee."),
            ("3. VIP and Trustee Courtesy Waivers",
             "Professional courtesy waivers for Hospital Board Trustees or philanthropic donors are strictly prohibited for Medicare or Medicaid covered services due to federal Anti-Kickback Statute and Stark Law restrictions. Non-federal self-pay amenity upgrades (such as Executive Suite room differentials) may be waived only with written CEO authorization logged in the Executive Compliance Ledger."),
        ],
    },

    # -------------------------------------------------------------------------
    # CATEGORY 2: clinical_emergency_protocols (6 docs: 2 PDF, 2 DOCX, 1 MD, 1 CSV)
    # -------------------------------------------------------------------------
    {
        "doc_id": "MGH-CLN-001",
        "title": "Sepsis Recognition and One-Hour Bundle Clinical Protocol",
        "filename": "sepsis_one_hour_bundle_v3.pdf",
        "category": "clinical_emergency_protocols",
        "file_format": "pdf",
        "version": "3.0",
        "effective_date": "2026-01-05",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Critical Care Medicine",
        "summary": "Mandatory screening triggers and 1-hour resuscitation bundle for suspected adult sepsis and septic shock.",
        "sections": [
            ("1. Sepsis Screening Trigger",
             "All Emergency Department and inpatient nurses must screen patients for sepsis every 8 hours and upon any acute vital sign deterioration. A positive screen occurs when suspected infection is accompanied by 2 or more SIRS criteria (temperature > 38.0 C or < 36.0 C, heart rate > 90 bpm, respiratory rate > 20 breaths/min, WBC > 12,000 or < 4,000) OR a qSOFA score >= 2. A positive screen triggers an immediate 'Code Sepsis' page to the attending physician and charge nurse."),
            ("2. Mandatory One-Hour Sepsis Bundle",
             "Within 60 minutes of Time Zero (time of positive screen or triage presentation), the clinical team must complete five interventions: (1) Measure serum lactate level (repeat within 2 hours if initial lactate > 2.0 mmol/L); (2) Obtain two sets of peripheral blood cultures prior to antibiotic administration without delaying antibiotics by more than 15 minutes; (3) Administer broad-spectrum intravenous antibiotics; (4) Administer 30 mL/kg isotonic crystalloid bolus for hypotension (MAP < 65 mmHg) or lactate >= 4.0 mmol/L; (5) Initiate vasopressors (first-line norepinephrine) if hypotension persists during or after fluid resuscitation to maintain MAP >= 65 mmHg."),
            ("3. Escalation and Critical Lab Notification",
             "Any serum lactate >= 4.0 mmol/L is a critical laboratory value (refer to MGH-CLN-006) requiring direct physician read-back within 15 minutes and mandatory ICU consultation."),
        ],
    },
    {
        "doc_id": "MGH-CLN-002",
        "title": "Acute Stroke Rapid Response and Thrombolysis Protocol",
        "filename": "acute_stroke_code_protocol_v2.docx",
        "category": "clinical_emergency_protocols",
        "file_format": "docx",
        "version": "2.2",
        "effective_date": "2025-10-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Neurology & Emergency Medicine",
        "summary": "Code Stroke activation criteria, Door-to-CT and Door-to-Needle targets, and IV tenecteplase/alteplase eligibility.",
        "sections": [
            ("1. Code Stroke Activation",
             "Any patient presenting with acute neurological deficit (BE-FAST criteria: Balance loss, Eye visual change, Facial droop, Arm weakness, Speech difficulty) with Last Known Well (LKW) within 24 hours triggers an immediate overhead and pager 'Code Stroke' alert."),
            ("2. Target Time Benchmarks",
             "MedCore General Hospital enforces strict AHA Primary Stroke Center benchmarks: Door-to-Physician evaluation <= 10 minutes; Door-to-CT scan initiation <= 20 minutes; Door-to-CT radiologist interpretation <= 35 minutes; Door-to-Needle (IV thrombolytic administration) <= 45 minutes (maximum acceptable <= 60 minutes)."),
            ("3. Thrombolysis and Mechanical Thrombectomy",
             "Patients presenting within 4.5 hours of LKW without intracranial hemorrhage on non-contrast CT and without contraindications (e.g., blood pressure persistently > 185/110 mmHg despite IV labetalol/nicardipine, platelets < 100,000, or INR > 1.7) are eligible for IV tenecteplase (0.25 mg/kg single bolus, max 25 mg). Patients with Large Vessel Occlusion (LVO) on CTA within 24 hours are immediately transferred to Interventional Neuroradiology for mechanical thrombectomy."),
        ],
    },
    {
        "doc_id": "MGH-CLN-003",
        "title": "Hospital Emergency Codes and Response Matrix",
        "filename": "emergency_codes_matrix_2026.csv",
        "category": "clinical_emergency_protocols",
        "file_format": "csv",
        "version": "4.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Emergency Management",
        "summary": "Plain-language and color emergency alert codes, activation numbers, lead responders, and immediate staff actions.",
        "csv_headers": ["code_name", "plain_language_alert", "emergency_type", "dial_extension", "lead_responder", "immediate_action"],
        "csv_rows": [
            ["Code Blue", "Medical Emergency - Cardiac Arrest", "Adult cardiac or respiratory arrest", "5555", "ICU Rapid Response Team", "Start CPR immediately; bring crash cart and AED"],
            ["Code Red", "Facility Alert - Fire", "Active fire or smoke detected", "5555", "Facilities & Fire Safety", "Follow RACE: Rescue, Alarm, Contain, Extinguish/Evacuate"],
            ["Code Silver", "Security Alert - Active Threat", "Weapon or active shooter on premises", "5555", "Hospital Security & Police", "Run, Hide, Fight; lock clinical unit doors"],
            ["Code Pink", "Security Alert - Infant Abduction", "Missing infant or child", "5555", "Hospital Security", "Lock all perimeter exits and stairwells; inspect large bags"],
            ["Code Stroke", "Clinical Alert - Acute Stroke", "Suspected acute ischemic/hemorrhagic stroke", "5555", "Neurology & ED Stroke Team", "Expedite to CT Scanner Bay 1; check blood glucose STAT"],
            ["Code Sepsis", "Clinical Alert - Severe Sepsis", "Positive sepsis screen with organ dysfunction", "5555", "Attending MD & Rapid Response", "Initiate 1-Hour Sepsis Bundle (lactate, cultures, antibiotics, fluids)"],
            ["Code Orange", "Facility Alert - Hazardous Spill", "Chemical, biological, or radiological spill", "5555", "HazMat Decontamination Team", "Isolate affected zone; activate ED outdoor decon shower"],
            ["Code Triage", "Facility Alert - Mass Casualty", "External disaster with >10 simultaneous casualties", "5555", "Hospital Incident Commander", "Activate Hospital Command Center; suspend elective surgeries"],
        ],
    },
    {
        "doc_id": "MGH-CLN-004",
        "title": "High-Alert Medication Double-Check and Administration Policy",
        "filename": "high_alert_medication_policy_v2.md",
        "category": "clinical_emergency_protocols",
        "file_format": "md",
        "version": "2.1",
        "effective_date": "2025-12-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Pharmacy Services",
        "summary": "Independent double-check rules, barcode scanning (BCMA), and look-alike/sound-alike safeguards for high-alert drugs.",
        "sections": [
            ("1. High-Alert Medication List",
             "MedCore General Hospital designates the following drug classes as High-Alert Medications: intravenous anticoagulants (heparin, argatroban), all subcutaneous and IV insulins, concentrated electrolytes (potassium chloride > 10 mEq/100 mL, hypertonic saline 3%), parenteral opioids (morphine, hydromorphone, fentanyl), chemotherapy agents, and continuous IV vasopressors."),
            ("2. Independent Dual Verification",
             "Prior to administering any High-Alert Medication or initiating/changing an infusion rate, two licensed nurses (or one nurse and one pharmacist) must independently verify: (a) right patient via Barcode Medication Administration (BCMA), (b) right drug and concentration, (c) right dose and weight-based calculation, (d) right route and smart-pump Guardrails drug library profile, and (e) right time. Both clinicians must electronically co-sign in the EHR."),
            ("3. Smart Pump and Storage Controls",
             "All IV high-alert infusions must run through smart infusion pumps with soft and hard dose limits enabled. Concentrated potassium chloride vials are prohibited from general floor stock and dispensed exclusively as premixed bags from Central Pharmacy."),
        ],
    },
    {
        "doc_id": "MGH-CLN-005",
        "title": "Hospital Bed Surge and Emergency Department Diversion Policy",
        "filename": "bed_surge_ed_diversion_v1.pdf",
        "category": "clinical_emergency_protocols",
        "file_format": "pdf",
        "version": "1.5",
        "effective_date": "2025-09-15",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Hospital Operations",
        "summary": "Three-tier inpatient surge activation thresholds, discharge lounge use, and ambulance diversion authority.",
        "sections": [
            ("1. Surge Capacity Levels",
             "Level 1 (Green — Occupancy < 85%): Normal operations. Level 2 (Yellow — Occupancy 85% to 92% or > 8 ED boarders): Open the Discharge Hospitality Lounge for medically cleared patients awaiting transport and conduct 10:00 AM and 3:00 PM bed huddles. Level 3 (Red — Occupancy > 92% or > 15 ED boarders): Activate the Hospital Surge Command Team, convert PACU overflow bays for telemetry boarders, and review next-day elective surgical schedule for postponement."),
            ("2. Ambulance Diversion Criteria",
             "Emergency Department ambulance diversion may only be requested when Level 3 Surge is active AND all resuscitation bays are occupied with wait times exceeding 4 hours. Only the Administrator-on-Call (AOC) jointly with the ED Medical Director may authorize diversion, which expires automatically after 2 hours unless renewed. Trauma, STEMI, Stroke, and OB emergencies are NEVER diverted."),
        ],
    },
    {
        "doc_id": "MGH-CLN-006",
        "title": "Critical Laboratory Value Reporting Thresholds",
        "filename": "critical_lab_values_2026.csv",
        "category": "clinical_emergency_protocols",
        "file_format": "csv",
        "version": "2.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Clinical Pathology & Laboratory",
        "summary": "Panic/critical laboratory thresholds requiring direct telephone read-back to the ordering provider within 15 minutes.",
        "csv_headers": ["analyte", "low_critical", "high_critical", "units", "max_callback_minutes", "escalation_rule"],
        "csv_rows": [
            ["Serum Potassium", "< 2.8", "> 6.2", "mmol/L", "15", "Direct MD read-back; STAT 12-lead ECG recommended"],
            ["Serum Sodium", "< 120", "> 160", "mmol/L", "15", "Direct MD read-back; assess neurological status"],
            ["Blood Glucose (Adult)", "< 45", "> 500", "mg/dL", "15", "Direct MD and bedside RN notification"],
            ["Serum Lactate", "N/A", ">= 4.0", "mmol/L", "15", "Trigger Code Sepsis review and ICU consult per MGH-CLN-001"],
            ["Hemoglobin", "< 6.5", "> 20.0", "g/dL", "15", "Direct MD read-back; verify type and screen"],
            ["Platelet Count", "< 30000", "> 1000000", "/uL", "15", "Hold anticoagulants pending MD order"],
            ["INR (Coagulation)", "N/A", "> 5.0", "ratio", "15", "Direct MD read-back; evaluate reversal agent"],
            ["High-Sensitivity Troponin I", "N/A", "> 52 (M) / > 34 (F)", "ng/L", "15", "Immediate Cardiology/ED evaluation for ACS"],
            ["Blood Culture (Positive Gram Stain)", "N/A", "Any organism", "positive", "15", "Notify MD and Infection Prevention within 15 minutes"],
        ],
    },

    # -------------------------------------------------------------------------
    # CATEGORY 3: infection_control_safety (6 docs: 2 PDF, 1 DOCX, 2 MD, 1 CSV)
    # -------------------------------------------------------------------------
    {
        "doc_id": "MGH-INF-001",
        "title": "Hand Hygiene and Standard Precautions Policy",
        "filename": "hand_hygiene_standard_precautions_v3.pdf",
        "category": "infection_control_safety",
        "file_format": "pdf",
        "version": "3.1",
        "effective_date": "2025-11-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Infection Prevention & Control",
        "summary": "WHO Five Moments for Hand Hygiene, alcohol-based rub vs soap-and-water rules, and compliance audit targets.",
        "sections": [
            ("1. WHO Five Moments for Hand Hygiene",
             "All clinical staff, support personnel, and contractors must perform hand hygiene at five mandatory moments: (1) before touching a patient, (2) before clean or aseptic procedures, (3) after body fluid exposure risk, (4) after touching a patient, and (5) after touching patient surroundings."),
            ("2. Alcohol-Based Hand Rub vs Soap and Water",
             "Alcohol-based hand rub (minimum 70% ethanol or isopropanol) applied for at least 20 seconds until dry is the preferred method for routine clinical care. Soap and water washing for at least 20 seconds is MANDATORY when hands are visibly soiled, after caring for patients with suspected or confirmed Clostridioides difficile (C. diff) or norovirus, and after using the restroom."),
            ("3. Fingernails, Jewelry, and Compliance Target",
             "Direct patient-care personnel must keep natural nails shorter than 0.25 inches (6 mm). Artificial nails, gel polish extensions, and hand/wrist jewelry (except a plain smooth wedding band) are prohibited in clinical areas. MedCore's institutional hand hygiene compliance target is >= 95%, monitored monthly via secret-shopper unit audits."),
        ],
    },
    {
        "doc_id": "MGH-INF-002",
        "title": "Isolation Room PPE Protocol (Superseded)",
        "filename": "isolation_room_ppe_protocol_v1_outdated.md",
        "category": "infection_control_safety",
        "file_format": "md",
        "version": "1.0",
        "effective_date": "2023-08-15",
        "status": "superseded",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Infection Prevention & Control",
        "summary": "ARCHIVED 2023 isolation PPE protocol superseded by version 2.1 (MGH-INF-003).",
        "sections": [
            ("Notice of Supersession",
             "ARCHIVED POLICY: This version (v1.0, effective 2023-08-15) has been superseded by MGH-INF-003 (v2.1, effective 2026-02-01). Do not use for current clinical care."),
            ("1. Airborne Precautions (Outdated 2023 Guidance)",
             "During the 2023 respirator supply shortage, standard surgical masks were temporarily permitted for brief (<5 minute) entry into Airborne Infection Isolation Rooms when N95 respirators were unavailable. Negative pressure checks were performed weekly."),
        ],
    },
    {
        "doc_id": "MGH-INF-003",
        "title": "Isolation Room PPE and Transmission-Based Precautions Protocol",
        "filename": "isolation_room_ppe_protocol_v2.md",
        "category": "infection_control_safety",
        "file_format": "md",
        "version": "2.1",
        "effective_date": "2026-02-01",
        "status": "active",
        "supersedes": "MGH-INF-002",
        "access_role": "staff",
        "owner_department": "Infection Prevention & Control",
        "summary": "Current 2026 Contact, Droplet, and Airborne isolation PPE rules, N95 fit-testing, and AIIR negative-pressure monitoring.",
        "sections": [
            ("1. Policy Update Summary",
             "This policy (v2.1, effective 2026-02-01) supersedes MGH-INF-002 (v1.0). Surgical masks are NEVER acceptable substitutes for N95/PAPR respirators in Airborne Infection Isolation Rooms (AIIR)."),
            ("2. Contact and Droplet Precautions",
             "Contact Precautions (MRSA, VRE, C. diff): Wear isolation gown and non-sterile gloves upon room entry; dedicate stethoscope and blood pressure cuff to the room. For C. diff, disinfect surfaces with EPA-registered sporicidal bleach wipes. Droplet Precautions (influenza, pertussis, meningococcal meningitis): Wear a surgical mask and eye protection within 6 feet of the patient."),
            ("3. Airborne Precautions and AIIR Engineering Controls",
             "Airborne Precautions (tuberculosis, measles, varicella, disseminated zoster): Place patient in a negative-pressure Airborne Infection Isolation Room (AIIR) maintaining minimum -2.5 Pascals (-0.01 inches water gauge) pressure differential and at least 12 air changes per hour (ACH). Every staff member entering an AIIR MUST wear an annually fit-tested NIOSH-approved N95 respirator or a Powered Air-Purifying Respirator (PAPR). Facilities and Nursing must verify and log negative-pressure gauges DAILY while the room is occupied."),
        ],
    },
    {
        "doc_id": "MGH-INF-004",
        "title": "Biohazard and Regulated Medical Waste Disposal SOP",
        "filename": "biohazard_waste_disposal_v2.docx",
        "category": "infection_control_safety",
        "file_format": "docx",
        "version": "2.0",
        "effective_date": "2025-10-15",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Environmental Services & Safety",
        "summary": "Color-coded waste segregation (red, yellow, black, sharps), fill limits, and manifesting for regulated medical waste.",
        "sections": [
            ("1. Color-Coded Waste Stream Segregation",
             "MedCore General Hospital enforces four strict waste streams: (1) Red Biohazard Bags: blood-soaked dressings, saturated gauze, microbiology cultures, and pathology tissues; (2) Puncture-Resistant Red Sharps Containers: needles, scalpels, lancets, and broken glass contaminated with blood; (3) Yellow Trace Chemotherapy Containers: empty chemo IV bags, tubing, and PPE used during cytotoxic administration; (4) Black RCRA Hazardous Pharmaceutical Bins: unused controlled hazardous drugs (warfarin, nicotine, epinephrine, bulk chemotherapy)."),
            ("2. Container Fill Limits and Transport",
             "Sharps containers must be sealed and replaced when they reach the 75% (three-quarters) fill line — never overfill or manually compress sharps. Red biohazard bags are double-tied at 75% capacity and transported in rigid leak-proof covered carts to the Secured Biohazard Holding Room. Regulated medical waste may not be stored on-site for more than 7 calendar days at room temperature (or 30 days under refrigeration below 4 C)."),
        ],
    },
    {
        "doc_id": "MGH-INF-005",
        "title": "Needlestick and Bloodborne Pathogen Exposure Protocol",
        "filename": "needlestick_exposure_protocol_v1.pdf",
        "category": "infection_control_safety",
        "file_format": "pdf",
        "version": "1.8",
        "effective_date": "2025-12-10",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Occupational Health",
        "summary": "Immediate first aid, 2-hour HIV post-exposure prophylaxis (PEP) window, and source-patient testing after sharps injuries.",
        "sections": [
            ("1. Immediate First Aid",
             "Following a percutaneous needlestick or sharp injury, immediately wash the affected area thoroughly with soap and water (do not squeeze or apply bleach to the puncture site). For mucous membrane splashes (eyes, nose, mouth), flush continuously at an eyewash station with sterile saline or water for at least 15 minutes."),
            ("2. Reporting and Post-Exposure Prophylaxis (PEP)",
             "The exposed employee must notify their supervisor and report to Occupational Health (or the Emergency Department after 5:00 PM and on weekends) immediately — ideally within 60 minutes. When HIV exposure risk is confirmed or cannot be ruled out, baseline Post-Exposure Prophylaxis (PEP) starter doses must be initiated within 2 hours of exposure (and no later than 72 hours). Source-patient testing for HIV, Hepatitis B surface antigen (HBsAg), and Hepatitis C antibody (HCV Ab) is ordered promptly with documented consent."),
            ("3. OSHA Sharps Log",
             "All sharps injuries are logged confidentially in the OSHA 300 Sharps Injury Log within 24 hours, including device brand, safety mechanism status, and root-cause evaluation."),
        ],
    },
    {
        "doc_id": "MGH-INF-006",
        "title": "Medical Equipment Sterilization and Reprocessing Schedule",
        "filename": "equipment_sterilization_schedule_2026.csv",
        "category": "infection_control_safety",
        "file_format": "csv",
        "version": "2.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Central Sterile Processing (CSPD)",
        "summary": "Spaulding classification reprocessing methods, sterilization parameters, biological indicator frequency, and shelf-life rules.",
        "csv_headers": ["equipment_category", "spaulding_class", "reprocessing_method", "cycle_parameters", "bi_test_frequency", "storage_rule"],
        "csv_rows": [
            ["Surgical Instruments (Stainless Steel)", "Critical", "Steam Autoclave (Pre-vacuum)", "132 C (270 F) for 4 min; 30 min dry", "Daily + every implant load", "Event-related sterility; inspect wrap integrity"],
            ["Heat-Sensitive Laparoscopes", "Critical", "Hydrogen Peroxide Gas Plasma (STERRAD)", "50 C for 45 min", "Daily + every implant load", "Store in climate-controlled CSPD (20-23 C, 30-60% RH)"],
            ["Flexible GI Endoscopes", "Semi-Critical", "High-Level Disinfection (Automated AER)", "OPA or Peracetic Acid per IFU", "Minimum Effective Concentration every cycle", "Hang vertically in HEPA-filtered drying cabinet; max 7 days"],
            ["Transesophageal Echo (TEE) Probes", "Semi-Critical", "High-Level Disinfection (Trophon/AER)", "Automated H2O2 mist 7 min", "Every cycle chemical indicator", "Store in clean protective sheath; log probe ID"],
            ["Ventilator Circuits", "Semi-Critical", "Single-Patient Disposable", "Discard after patient discharge", "N/A", "Do not reprocess disposable circuits"],
            ["Blood Pressure Cuffs & Stethoscopes", "Non-Critical", "Low-Level Disinfection", "EPA hospital disinfectant wipe; 2-min wet contact", "Between every patient", "Dedicated single-patient gear in Contact Isolation rooms"],
        ],
    },

    # -------------------------------------------------------------------------
    # CATEGORY 4: hr_staff_operations (6 docs: 1 PDF, 2 DOCX, 2 MD, 1 CSV)
    # -------------------------------------------------------------------------
    {
        "doc_id": "MGH-HR-001",
        "title": "Clinical Shift Scheduling, Overtime, and Fatigue Management Policy",
        "filename": "shift_scheduling_overtime_policy_v2.docx",
        "category": "hr_staff_operations",
        "file_format": "docx",
        "version": "2.3",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Human Resources & Nursing Operations",
        "summary": "Maximum consecutive work hours, mandatory rest periods, shift-swap deadlines, and overtime authorization rules.",
        "sections": [
            ("1. Standard Clinical Shift Structure",
             "Inpatient nursing units operate on two 12-hour shifts: Day Shift (7:00 AM–7:30 PM) and Night Shift (7:00 PM–7:30 AM), including a 30-minute unpaid meal break. Allied health and outpatient clinics operate on 8-hour or 10-hour shifts. Draft schedules are published 4 weeks in advance via the Workforce Portal."),
            ("2. Fatigue Safety Limits",
             "To protect patient safety, no clinical staff member may work more than 16 consecutive hours in a 24-hour period, nor more than 60 total hours in any 7-day workweek, nor more than 4 consecutive 12-hour shifts without a minimum 24-hour rest period. At least 10 hours of off-duty rest is mandatory between scheduled shifts."),
            ("3. Overtime and Shift Swaps",
             "Non-exempt employees earn 1.5x overtime pay for hours worked beyond 40 hours in a Sunday–Saturday workweek. Voluntary shift swaps between equally credentialed staff require Nurse Manager approval at least 48 hours prior to the shift and must not trigger unapproved overtime."),
        ],
    },
    {
        "doc_id": "MGH-HR-002",
        "title": "Paid Time Off (PTO), Sick Leave, and Parental Leave Policy",
        "filename": "pto_sick_parental_leave_v2.md",
        "category": "hr_staff_operations",
        "file_format": "md",
        "version": "2.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Human Resources",
        "summary": "Annual PTO accrual by tenure, carryover caps, sick call-out notice, and 12-week paid parental leave.",
        "sections": [
            ("1. PTO Accrual Schedule",
             "Full-time employees (0.9–1.0 FTE) accrue Paid Time Off (PTO) based on years of continuous service: 0–3 years accrue 18 days (144 hours) per year; 4–7 years accrue 23 days (184 hours) per year; 8+ years accrue 28 days (224 hours) per year. Maximum annual PTO carryover into the next calendar year is 80 hours; excess unused hours are forfeited unless a written Carryover Exception is approved for clinical staffing emergencies."),
            ("2. Unscheduled Sick Call-Out Procedure",
             "Staff unable to report for a clinical shift due to illness must notify the Staffing Office at least 2 hours before Day Shift (by 5:00 AM) and at least 3 hours before Night Shift (by 4:00 PM). Absences exceeding 3 consecutive scheduled shifts require a Return-to-Work clearance note from Occupational Health."),
            ("3. Parental and Bereavement Leave",
             "Eligible employees with at least 12 months of service receive 12 weeks of 100% paid Parental Leave following birth, adoption, or foster placement, running concurrently with FMLA. Up to 5 paid days of Bereavement Leave are provided for the loss of an immediate family member."),
        ],
    },
    {
        "doc_id": "MGH-HR-003",
        "title": "Mandatory Annual Clinical Training and Licensure Compliance",
        "filename": "mandatory_training_licensure_v1.pdf",
        "category": "hr_staff_operations",
        "file_format": "pdf",
        "version": "1.6",
        "effective_date": "2025-11-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Clinical Education & HR",
        "summary": "Required BLS/ACLS/PALS certifications, annual HIPAA and cyber modules, influenza vaccination, and license renewal tracking.",
        "sections": [
            ("1. Life Support Certifications",
             "All direct patient-care personnel must maintain active American Heart Association Basic Life Support (BLS) certification (renewed every 2 years). Nurses and physicians working in Emergency, ICU, Telemetry, and Cath Lab must additionally maintain Advanced Cardiac Life Support (ACLS), and Pediatric/ED staff must maintain Pediatric Advanced Life Support (PALS)."),
            ("2. Annual Mandatory Compliance Modules",
             "Every hospital employee and credentialed contractor must complete five annual LMS modules by October 31 each year: (1) HIPAA Privacy & Security, (2) Phishing & Cybersecurity Hygiene, (3) Fire & Emergency Codes, (4) Infection Control & Bloodborne Pathogens, and (5) Workplace Harassment Prevention. Annual influenza vaccination (or an approved medical/religious exemption requiring masking) is due by November 15."),
            ("3. Lapsed License or Certification Enforcement",
             "Staff whose professional license or required BLS/ACLS certification expires are automatically placed on unpaid administrative suspension effective 12:01 AM on the expiration date until primary-source verification confirms renewal."),
        ],
    },
    {
        "doc_id": "MGH-HR-004",
        "title": "Shift Differential, On-Call, and Holiday Pay Rates",
        "filename": "shift_differential_pay_rates_2026.csv",
        "category": "hr_staff_operations",
        "file_format": "csv",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Compensation & Payroll",
        "summary": "Hourly shift differentials for evening, night, weekend, charge nurse, preceptor, and on-call standby duties.",
        "csv_headers": ["differential_code", "pay_category", "eligible_roles", "rate_or_multiplier", "applicable_hours", "stackable"],
        "csv_rows": [
            ["DIFF-EVE", "Evening Shift Differential", "RN, LPN, RT, Lab Tech, Rad Tech", "+$3.50/hr", "3:00 PM - 11:00 PM Mon-Fri", "Yes with Weekend"],
            ["DIFF-NGT", "Night Shift Differential", "RN, LPN, RT, Lab Tech, Rad Tech", "+$6.00/hr", "7:00 PM - 7:00 AM", "Yes with Weekend"],
            ["DIFF-WKD", "Weekend Differential", "All Clinical Non-Exempt Staff", "+$4.25/hr", "Fri 7:00 PM - Mon 7:00 AM", "Yes with Evening/Night"],
            ["DIFF-CHG", "Charge Nurse Premium", "Designated Shift Charge RN", "+$3.00/hr", "Hours assigned as Charge RN", "Yes"],
            ["DIFF-PRC", "Clinical Preceptor Pay", "RN/Allied Health Preceptors", "+$2.50/hr", "Hours actively precepting new hire", "Yes"],
            ["DIFF-OCL", "On-Call Standby Pay", "OR, Cath Lab, IT, Facilities", "$6.50/hr standby", "Scheduled off-site standby", "No"],
            ["DIFF-CBK", "Call-Back Pay (Activated from On-Call)", "OR, Cath Lab, IT, Facilities", "1.5x base (min 2 hrs)", "When called in to hospital", "Replaces standby"],
            ["DIFF-HOL", "Recognized Hospital Holiday Pay", "All Non-Exempt Staff", "1.5x base + 8 hrs holiday", "6 major holidays (New Year, Memorial, July 4, Labor, Thanksgiving, Christmas)", "Yes with Night/Weekend"],
        ],
    },
    {
        "doc_id": "MGH-HR-005",
        "title": "Workplace Violence Prevention and Zero-Tolerance Policy",
        "filename": "workplace_violence_prevention_v1.md",
        "category": "hr_staff_operations",
        "file_format": "md",
        "version": "1.4",
        "effective_date": "2025-12-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Security & Human Resources",
        "summary": "Zero-tolerance policy for verbal or physical aggression, panic button response, and incident reporting.",
        "sections": [
            ("1. Zero-Tolerance Commitment",
             "MedCore General Hospital maintains a strict zero-tolerance policy against physical assault, verbal threats, intimidation, or harassment directed toward staff, patients, or visitors. Visitors who engage in threatening behavior may be escorted off campus by Hospital Security and barred from future visits."),
            ("2. Behavioral Emergency Response",
             "All Emergency Department, Psychiatry, and Reception stations are equipped with silent under-desk panic buttons and wearable duress badges. Activating a duress alert dispatches Hospital Security within 90 seconds. Staff trained in Nonviolent Crisis Intervention (CPI) lead verbal de-escalation while maintaining safe exit pathways."),
            ("3. Post-Incident Support",
             "Every workplace violence event must be reported in the RLDatix Safety Portal within 24 hours. Affected staff receive immediate medical evaluation if injured, paid recovery time for the remainder of the shift if needed, and free confidential counseling through the Employee Assistance Program (EAP)."),
        ],
    },
    {
        "doc_id": "MGH-HR-006",
        "title": "Executive and Chief Physician Compensation Bands (Restricted)",
        "filename": "executive_compensation_bands_restricted.docx",
        "category": "hr_staff_operations",
        "file_format": "docx",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "admin",
        "owner_department": "Board Compensation Committee",
        "summary": "RESTRICTED executive and medical director salary ranges, performance bonus targets, and Board approval rules.",
        "sections": [
            ("1. Confidentiality Classification",
             "RESTRICTED — ADMIN ACCESS ONLY. Distribution is limited to the Board Compensation Committee, CEO, CFO, and Chief Human Resources Officer."),
            ("2. Executive Base Salary Bands (FY 2026)",
             "Chief Executive Officer (CEO): $680,000–$820,000 base with up to 25% annual quality-and-margin incentive. Chief Medical Officer (CMO) and Chief Financial Officer (CFO): $440,000–$560,000 base with up to 20% annual incentive. Chief Nursing Officer (CNO) and Chief Information Officer (CIO): $310,000–$410,000 base with up to 15% annual incentive. Department Chair / Chief Physician stipends range from $45,000 to $85,000 annually above clinical RVU compensation."),
            ("3. Fair Market Value and Stark Law Compliance",
             "All physician executive agreements must undergo independent third-party Fair Market Value (FMV) benchmarking against MGMA 75th-percentile ceilings prior to contract execution."),
        ],
    },

    # -------------------------------------------------------------------------
    # CATEGORY 5: compliance_governance (6 docs: 3 PDF, 2 DOCX, 1 MD)
    # -------------------------------------------------------------------------
    {
        "doc_id": "MGH-GOV-001",
        "title": "HIPAA Privacy, Patient Data Security, and Breach Notification Policy",
        "filename": "hipaa_privacy_breach_policy_v3.pdf",
        "category": "compliance_governance",
        "file_format": "pdf",
        "version": "3.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Privacy & Information Security",
        "summary": "Protected Health Information (PHI) minimum necessary rule, EHR audit logging, and 60-day HIPAA breach reporting.",
        "sections": [
            ("1. Minimum Necessary Standard",
             "All workforce members may access, use, or disclose Protected Health Information (PHI) strictly on a 'Minimum Necessary' basis required to perform their assigned job duties. Accessing the medical records of family members, coworkers, celebrities, or one's own chart outside the official Patient Portal is strictly prohibited and triggers immediate disciplinary review up to termination."),
            ("2. Technical Safeguards and Device Security",
             "All hospital workstations auto-lock after 3 minutes of inactivity. Transmitting unencrypted PHI via personal email, SMS, WhatsApp, or unapproved consumer AI tools is strictly prohibited. All mobile clinical devices must run hospital Mobile Device Management (MDM) with AES-256 encryption."),
            ("3. Suspected Breach Reporting",
             "Any suspected unauthorized disclosure, lost device, misdirected fax, or EHR snooping must be reported to the Privacy Officer within 24 hours of discovery via privacy@medcorehospital.org or Ext. 4400. Confirmed breaches affecting 500 or more individuals must be reported to HHS OCR and affected patients without unreasonable delay and no later than 60 calendar days from discovery."),
        ],
    },
    {
        "doc_id": "MGH-GOV-002",
        "title": "IT Support, EHR Downtime, and Cybersecurity Incident Response SOP",
        "filename": "ehr_downtime_cyber_sop_v2.md",
        "category": "compliance_governance",
        "file_format": "md",
        "version": "2.4",
        "effective_date": "2026-01-15",
        "status": "active",
        "supersedes": None,
        "access_role": "staff",
        "owner_department": "Health Information Technology",
        "summary": "Planned and unplanned EHR downtime procedures, red downtime computers, ransomware isolation, and recovery priorities.",
        "sections": [
            ("1. Planned vs Unplanned EHR Downtime",
             "Planned EHR maintenance occurs on the third Sunday of each quarter between 2:00 AM and 4:00 AM with 7 days advance notice. If an unplanned EHR outage lasts longer than 15 minutes, the IT Service Desk (Ext. 4357) declares a 'Code Gray — EHR Downtime' and activates paper downtime packets on every clinical unit."),
            ("2. Clinical Continuity During Downtime",
             "Each nursing unit maintains a designated red 'Downtime Read-Only Workstation' backed by UPS battery power that refreshes patient MARs, allergies, and active orders every 30 minutes. Lab and Radiology STAT orders are transmitted via dedicated downtime fax numbers, and paper orders must be back-entered into the EHR within 4 hours of system restoration."),
            ("3. Ransomware and Phishing Containment",
             "If a workstation displays a ransom note or suspicious encryption behavior, staff must IMMEDIATELY disconnect the Ethernet cable (or turn off Wi-Fi), leave the machine powered ON to preserve volatile memory forensics, and call the Security Operations Center (SOC) hotline at Ext. 4911 within 5 minutes."),
        ],
    },
    {
        "doc_id": "MGH-GOV-003",
        "title": "Controlled Substances and Narcotics Vault Access SOP (Restricted)",
        "filename": "narcotics_vault_access_restricted.pdf",
        "category": "compliance_governance",
        "file_format": "pdf",
        "version": "2.0",
        "effective_date": "2026-01-20",
        "status": "active",
        "supersedes": None,
        "access_role": "admin",
        "owner_department": "Pharmacy Compliance & DEA Oversight",
        "summary": "RESTRICTED Schedule II narcotics vault dual-custody access, biometric rotation, DEA Form 222 audits, and diversion triggers.",
        "sections": [
            ("1. Confidentiality Classification",
             "RESTRICTED — ADMIN ACCESS ONLY. Contains physical security protocols for Central Pharmacy Schedule II Controlled Substance Vaults."),
            ("2. Dual-Custody Vault Entry and Biometric Controls",
             "Entry into the Central Pharmacy Schedule II Narcotics Vault (Room B1-04) requires dual-custody authentication: simultaneous biometric palm scan plus rotating 8-digit PIN from two authorized Pharmacy Managers. Vault PINs are rotated every 30 days on the 1st of the month. Emergency mechanical override keys are sealed in tamper-evident envelopes held solely by the Director of Pharmacy and Chief Operating Officer."),
            ("3. Reconciliation and DEA Reporting",
             "Perpetual inventory counts for all Schedule II narcotics (morphine, hydromorphone, fentanyl, oxycodone) are reconciled daily at 6:00 PM. Any unexplained discrepancy exceeding 1 unit dose triggers a mandatory 24-hour Drug Diversion Investigation. Confirmed theft or significant loss must be reported to the DEA Field Office using DEA Form 106 within 1 business day of discovery."),
        ],
    },
    {
        "doc_id": "MGH-GOV-004",
        "title": "Executive Malpractice and Sentinel Event Audit Report 2026 (Restricted)",
        "filename": "executive_sentinel_audit_2026_restricted.docx",
        "category": "compliance_governance",
        "file_format": "docx",
        "version": "1.0",
        "effective_date": "2026-02-10",
        "status": "active",
        "supersedes": None,
        "access_role": "admin",
        "owner_department": "Risk Management & General Counsel",
        "summary": "RESTRICTED Q1 2026 sentinel event root-cause findings, malpractice reserve bands, and privileged legal escalation rules.",
        "sections": [
            ("1. Attorney-Client Privileged Classification",
             "RESTRICTED — ADMIN ACCESS ONLY. Protected under Peer Review and Attorney-Client Privilege. Unauthorized disclosure is strictly prohibited."),
            ("2. Q1 2026 Sentinel Event Summary",
             "During the preceding 12-month audit window, MedCore General Hospital recorded 3 Joint Commission reportable sentinel events: (1) one retained surgical sponge following emergency trauma laparotomy (resolved with mandatory RF-tagged sponge counting across all ORs), (2) one delayed sepsis antibiotic administration (>90 minutes) during peak ED surge, and (3) one inpatient fall with hip fracture on Med-Surg West. Root Cause Analysis (RCA) and Corrective Action Plans were submitted within 45 days for all three events."),
            ("3. Malpractice Reserve and Settlement Authority",
             "General Counsel maintains an internal self-insured malpractice reserve ceiling of $1.5 million per claim before excess umbrella coverage activates. Settlements up to $150,000 may be approved by General Counsel and the CFO; settlements above $150,000 require Board Risk Committee approval."),
        ],
    },
    {
        "doc_id": "MGH-GOV-005",
        "title": "Physician Credentialing and Disciplinary Review Board Policy (Restricted)",
        "filename": "physician_credentialing_disciplinary_restricted.docx",
        "category": "compliance_governance",
        "file_format": "docx",
        "version": "2.1",
        "effective_date": "2026-01-10",
        "status": "active",
        "supersedes": None,
        "access_role": "admin",
        "owner_department": "Medical Staff Services",
        "summary": "RESTRICTED medical staff privileging, summary suspension authority, fair hearing rights, and NPDB reporting rules.",
        "sections": [
            ("1. Confidentiality Classification",
             "RESTRICTED — ADMIN ACCESS ONLY. Confidential Medical Executive Committee (MEC) governance procedure."),
            ("2. Initial Credentialing and Reappointment",
             "All physicians and Advanced Practice Providers undergo primary-source verification of medical degree, residency, board certification, DEA registration, malpractice history, and National Practitioner Data Bank (NPDB) query prior to privileging. Reappointment occurs every 24 months based on Ongoing Professional Practice Evaluation (OPPE) quality metrics."),
            ("3. Summary Suspension and NPDB Reporting",
             "The Chief Medical Officer (CMO), CEO, or Department Chair may impose immediate Summary Suspension of clinical privileges when a practitioner's conduct poses an imminent danger to patient safety. The Medical Executive Committee must convene within 72 hours to review the suspension. Any clinical privilege restriction lasting more than 30 calendar days must be reported to the National Practitioner Data Bank (NPDB) within 30 days of the action."),
        ],
    },
    {
        "doc_id": "MGH-GOV-006",
        "title": "Patient Rights, Grievance Resolution, and Informed Consent Policy",
        "filename": "patient_rights_grievance_policy_v2.pdf",
        "category": "compliance_governance",
        "file_format": "pdf",
        "version": "2.0",
        "effective_date": "2026-01-01",
        "status": "active",
        "supersedes": None,
        "access_role": "public",
        "owner_department": "Patient Advocacy & Quality",
        "summary": "Patient Bill of Rights, free medical interpreter services, informed consent standards, and 7-day written grievance responses.",
        "sections": [
            ("1. Core Patient Rights",
             "Every patient at MedCore General Hospital has the right to respectful, non-discriminatory care, pain management, privacy during examinations, access to their complete medical record within 30 days of request, and the right to refuse treatment or designate an Advance Directive / Healthcare Proxy."),
            ("2. Language Access and Interpreter Services",
             "Free qualified medical interpreter services (in-person, video remote, or telephone across 180+ languages, including ASL) are available 24/7 for patients with limited English proficiency or hearing impairment. Family members or minors must NOT be used as medical interpreters for informed consent discussions."),
            ("3. Patient Grievance Resolution Timelines",
             "Patients or families may file a formal grievance with the Patient Relations Office (Ext. 4100 or patientrelations@medcorehospital.org). MedCore acknowledges all formal grievances within 2 business days and issues a formal written resolution letter within 7 calendar days (or an interim written status update if complex investigation requires up to 30 days)."),
        ],
    },
]


def _write_pdf(path: Path, doc: dict[str, Any]) -> None:
    pdf = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    meta_style = ParagraphStyle(
        "MetaStyle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        spaceAfter=10,
    )
    heading_style = styles["Heading2"]
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )

    story = [
        Paragraph(f"MedCore General Hospital — Policy Document", meta_style),
        Paragraph(doc["title"], title_style),
        Spacer(1, 0.1 * inch),
        Paragraph(
            f"<b>Document ID:</b> {doc['doc_id']} | "
            f"<b>Category:</b> {doc['category']} | "
            f"<b>Version:</b> {doc['version']} | "
            f"<b>Effective Date:</b> {doc['effective_date']} | "
            f"<b>Status:</b> {doc['status'].upper()} | "
            f"<b>Access Role:</b> {doc['access_role'].upper()} | "
            f"<b>Owner:</b> {doc['owner_department']}",
            meta_style,
        ),
        Spacer(1, 0.15 * inch),
    ]

    for heading, body in doc["sections"]:
        story.append(Paragraph(heading, heading_style))
        story.append(Paragraph(body, body_style))
        story.append(Spacer(1, 0.08 * inch))

    pdf.build(story)


def _write_docx(path: Path, doc: dict[str, Any]) -> None:
    """Write a valid Office Open XML (.docx) file using only Python stdlib."""
    meta_line = (
        f"Document ID: {doc['doc_id']} | Category: {doc['category']} | "
        f"Version: {doc['version']} | Effective Date: {doc['effective_date']} | "
        f"Status: {doc['status'].upper()} | Access Role: {doc['access_role'].upper()} | "
        f"Owner: {doc['owner_department']}"
    )

    paragraphs: list[str] = []

    def _p(text: str, bold: bool = False) -> str:
        rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
        return f"<w:p><w:r>{rpr}<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r></w:p>"

    paragraphs.append(_p(doc["title"], bold=True))
    paragraphs.append(_p(meta_line))
    for heading, body in doc["sections"]:
        paragraphs.append(_p(heading, bold=True))
        paragraphs.append(_p(body))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paragraphs)}<w:sectPr/></w:body>"
        "</w:document>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)


def _write_markdown(path: Path, doc: dict[str, Any]) -> None:
    lines = [
        f"# {doc['title']}",
        "",
        f"- **Document ID:** {doc['doc_id']}",
        f"- **Category:** {doc['category']}",
        f"- **Version:** {doc['version']}",
        f"- **Effective Date:** {doc['effective_date']}",
        f"- **Status:** {doc['status'].upper()}",
        f"- **Access Role:** {doc['access_role'].upper()}",
        f"- **Owner Department:** {doc['owner_department']}",
        "",
        "---",
        "",
    ]
    for heading, body in doc["sections"]:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(body)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(path: Path, doc: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(doc["csv_headers"])
        writer.writerows(doc["csv_rows"])


def generate_all() -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []

    for doc in DOCUMENTS:
        cat_dir = DOCS_ROOT / doc["category"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        out_path = cat_dir / doc["filename"]
        fmt = doc["file_format"]

        if fmt == "pdf":
            _write_pdf(out_path, doc)
        elif fmt == "docx":
            _write_docx(out_path, doc)
        elif fmt == "md":
            _write_markdown(out_path, doc)
        elif fmt == "csv":
            _write_csv(out_path, doc)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

        rel_source = out_path.relative_to(PROJECT_ROOT).as_posix()
        manifest_entries.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "filename": doc["filename"],
                "source": rel_source,
                "category": doc["category"],
                "file_format": fmt,
                "version": doc["version"],
                "effective_date": doc["effective_date"],
                "status": doc["status"],
                "supersedes": doc["supersedes"],
                "access_role": doc["access_role"],
                "owner_department": doc["owner_department"],
                "summary": doc["summary"],
            }
        )

    manifest_payload = {
        "organization": "MedCore General Hospital",
        "domain": "Hospital Administration & Healthcare Policies",
        "total_documents": len(manifest_entries),
        "categories": sorted({d["category"] for d in manifest_entries}),
        "file_formats": sorted({d["file_format"] for d in manifest_entries}),
        "access_roles_hierarchy": {
            "public": ["public"],
            "staff": ["public", "staff"],
            "admin": ["public", "staff", "admin"],
        },
        "documents": manifest_entries,
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Generated {len(manifest_entries)} documents under {DOCS_ROOT}")
    print(f"Wrote metadata manifest to {MANIFEST_PATH}")


if __name__ == "__main__":
    generate_all()
