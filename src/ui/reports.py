from __future__ import annotations

import json
import math

import pandas as pd
import streamlit as st


def page_evaluation_reports() -> None:
    st.title("Báo cáo phiên giám sát")
    st.caption("Tổng hợp kết quả từ các lượt giám sát video trong phiên làm việc hiện tại.")
    reports = st.session_state.get("run_reports", [])
    if not reports:
        st.info("Chưa có báo cáo trong phiên này. Hãy chạy một lượt ở mục Giám sát trước.")
        return

    flat_rows = []
    for report in reports:
        flat_rows.append(
            {
                "Thời gian": report["timestamp"],
                "Chức năng": report["module"],
                "Đầu vào": report["input"],
                **report["metrics"],
            }
        )
    table = pd.json_normalize(flat_rows, sep=".").fillna("")
    st.metric("Số lượt giám sát", len(reports))
    st.dataframe(table, hide_index=True, width="stretch")

    line_runs = [
        report["metrics"]
        for report in reports
        if report["module"] in {"Line Crossing", "Video Monitoring"} and "ground_truth_IN" in report["metrics"]
    ]
    if line_runs:
        st.subheader("Đối chiếu VÀO / RA với số thật thủ công")
        line_table = pd.DataFrame(
            [
                {
                    "Số video": len(line_runs),
                    "Sai số tuyệt đối TB (VÀO)": sum(item["IN_absolute_error"] for item in line_runs) / len(line_runs),
                    "Sai số tuyệt đối TB (RA)": sum(item["OUT_absolute_error"] for item in line_runs) / len(line_runs),
                    "Sai số tuyệt đối TB (Tổng)": sum(item["total_absolute_error"] for item in line_runs) / len(line_runs),
                }
            ]
        )
        st.dataframe(line_table.round(2), hide_index=True, width="stretch")

    comparisons = [
        report["metrics"]
        for report in reports
        if report["module"] in {"Model Comparison", "Image / YOLO"} and "ground_truth" in report["metrics"]
    ]
    if comparisons:
        st.subheader("Đối chiếu số liệu ảnh có ground truth")
        rows = []
        for model, error_key in (("YOLO", "yolo_signed_error"), ("CSRNet", "csrnet_signed_error")):
            errors = [float(item[error_key]) for item in comparisons if error_key in item]
            if not errors:
                continue
            rows.append(
                {
                    "Mô hình": model,
                    "Số ảnh": len(errors),
                    "MAE": sum(abs(error) for error in errors) / len(errors),
                    "RMSE": math.sqrt(sum(error * error for error in errors) / len(errors)),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")

    selected_index = st.selectbox(
        "Chi tiết lượt chạy",
        range(len(reports)),
        format_func=lambda index: f"{reports[index]['module']} · {reports[index]['input']} · {reports[index]['timestamp']}",
    )
    st.json(reports[selected_index])
    report_json = json.dumps(reports, ensure_ascii=False, indent=2)
    csv_bytes = table.to_csv(index=False).encode("utf-8-sig")
    left, right = st.columns(2)
    left.download_button("Tải báo cáo JSON", report_json, "crowdvision_session_report.json", "application/json", width="stretch")
    right.download_button("Tải báo cáo CSV", csv_bytes, "crowdvision_session_report.csv", "text/csv", width="stretch")
    if st.button("Xóa báo cáo phiên này"):
        st.session_state["run_reports"] = []
        st.rerun()
