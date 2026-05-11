import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog, 
    QVBoxLayout, QHBoxLayout, QStackedWidget, QFrame, QGraphicsOpacityEffect, QSizePolicy
)
from PyQt5.QtCore import Qt, QPropertyAnimation, QRect, QEasingCurve
from PyQt5.QtGui import QPixmap, QFont, QIcon, QColor

from find_pdf_page import find_similar_pdf_page

QSS = """
QMainWindow {
    background-color: #1e1e2e;
}

/* Sidebar */
#sidebar {
    background-color: #181825;
    border-right: 1px solid #313244;
}

#sidebar QPushButton {
    background-color: transparent;
    color: #cdd6f4;
    text-align: left;
    padding: 15px 20px;
    font-size: 16px;
    border: none;
    border-radius: 8px;
    margin: 5px 10px;
}

#sidebar QPushButton:hover {
    background-color: #313244;
}

#sidebar QPushButton:checked {
    background-color: #89b4fa;
    color: #11111b;
    font-weight: bold;
}

/* Main Content */
QLabel#title {
    color: #cdd6f4;
    font-size: 28px;
    font-weight: bold;
    margin-bottom: 20px;
}

QLabel#subtitle {
    color: #a6adc8;
    font-size: 14px;
}

/* Custom Buttons */
QPushButton.action-btn {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    padding: 10px 20px;
    border-radius: 6px;
    font-size: 14px;
}

QPushButton.action-btn:hover {
    background-color: #45475a;
    border: 1px solid #89b4fa;
}

QPushButton#search-btn {
    background-color: #89b4fa;
    color: #11111b;
    font-weight: bold;
    font-size: 16px;
    padding: 12px;
    border-radius: 6px;
    border: none;
    margin-top: 20px;
}

QPushButton#search-btn:hover {
    background-color: #b4befe;
}

QPushButton#search-btn:disabled {
    background-color: #45475a;
    color: #7f849c;
}

/* Result Frame */
#result-frame {
    background-color: #11111b;
    border-radius: 12px;
    border: 2px dashed #45475a;
    padding: 10px;
}
"""

class FadeLabel(QLabel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.effect = QGraphicsOpacityEffect()
        self.setGraphicsEffect(self.effect)
        self.animation = QPropertyAnimation(self.effect, b"opacity")
        self.animation.setDuration(800) # 800 ms
        self.animation.setEasingCurve(QEasingCurve.InOutQuad)
        self.effect.setOpacity(0.0)

    def fade_in(self):
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.start()

class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision PDF Dashboard")
        self.resize(1000, 700)
        self.setStyleSheet(QSS)
        
        self.query_path = ""
        self.pdf_paths = []
        
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. Sidebar
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(220)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 20, 0, 20)
        sidebar_layout.setSpacing(5)

        logo_label = QLabel(" 👁 Vision PDF")
        logo_label.setStyleSheet("color: #89b4fa; font-size: 22px; font-weight: bold; margin-bottom: 30px; margin-left: 10px;")
        sidebar_layout.addWidget(logo_label)

        self.btn_home = QPushButton("🔍 Search Page")
        self.btn_home.setCheckable(True)
        self.btn_home.setChecked(True)
        self.btn_stats = QPushButton("📊 Statistics")
        self.btn_stats.setCheckable(True)
        
        sidebar_layout.addWidget(self.btn_home)
        sidebar_layout.addWidget(self.btn_stats)
        sidebar_layout.addStretch()

        self.btn_home.clicked.connect(lambda: self.switch_page(0))
        self.btn_stats.clicked.connect(lambda: self.switch_page(1))

        # 2. Main Content Area
        self.stacked_widget = QStackedWidget()
        self.page_search = self.create_search_page()
        self.page_stats = self.create_stats_page()
        
        self.stacked_widget.addWidget(self.page_search)
        self.stacked_widget.addWidget(self.page_stats)
        
        main_layout.addWidget(self.sidebar)
        main_layout.addWidget(self.stacked_widget)

    def create_search_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(15)

        title = QLabel("Find Image in PDF")
        title.setObjectName("title")
        subtitle = QLabel("Upload a PDF document and an image (photo or snippet) to find its exact location.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(subtitle)

        # File Selection Area
        file_layout = QHBoxLayout()
        
        self.lbl_pdf_path = QLabel("No PDFs selected")
        self.lbl_pdf_path.setObjectName("subtitle")
        btn_pdf = QPushButton("📂 Select PDFs")
        btn_pdf.setProperty("class", "action-btn")
        btn_pdf.clicked.connect(self.load_pdf)

        self.lbl_img_path = QLabel("No Image selected")
        self.lbl_img_path.setObjectName("subtitle")
        btn_img = QPushButton("🖼 Select Image")
        btn_img.setProperty("class", "action-btn")
        btn_img.clicked.connect(self.load_image)

        file_layout.addWidget(btn_pdf)
        file_layout.addWidget(self.lbl_pdf_path)
        file_layout.addStretch()
        file_layout.addWidget(btn_img)
        file_layout.addWidget(self.lbl_img_path)
        file_layout.addStretch()

        layout.addLayout(file_layout)

        # Search Button
        self.btn_search = QPushButton("Start Magical Search ✨")
        self.btn_search.setObjectName("search-btn")
        self.btn_search.clicked.connect(self.run_search)
        layout.addWidget(self.btn_search)

        # Refresh button to clear all selections and results
        self.btn_refresh = QPushButton("Refresh 🔄")
        self.btn_refresh.setObjectName("refresh-btn")
        self.btn_refresh.setProperty("class", "action-btn")
        self.btn_refresh.clicked.connect(self.reset_search)
        layout.addWidget(self.btn_refresh)

        # Status & Result
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("subtitle")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_status)

        # Result Frame
        self.result_frame = QFrame()
        self.result_frame.setObjectName("result-frame")
        self.result_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        result_layout = QVBoxLayout(self.result_frame)
        
        self.lbl_result_image = FadeLabel()
        self.lbl_result_image.setAlignment(Qt.AlignCenter)
        self.lbl_result_image.setScaledContents(False)
        result_layout.addWidget(self.lbl_result_image)
        
        layout.addWidget(self.result_frame)

        return page

    def create_stats_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(40, 40, 40, 40)
        
        title = QLabel("Dashboard Statistics")
        title.setObjectName("title")
        layout.addWidget(title)
        
        stat_text = QLabel("This area can contain search history, recent files, and performance metrics in the future.")
        stat_text.setObjectName("subtitle")
        layout.addWidget(stat_text)
        layout.addStretch()
        return page

    def switch_page(self, index):
        self.stacked_widget.setCurrentIndex(index)
        self.btn_home.setChecked(index == 0)
        self.btn_stats.setChecked(index == 1)

    def load_pdf(self):
        file_names, _ = QFileDialog.getOpenFileNames(self, "Open PDFs", "", "PDF Files (*.pdf)")
        if file_names:
            self.pdf_paths = file_names
            if len(file_names) == 1:
                short_name = file_names[0].split("/")[-1]
                self.lbl_pdf_path.setText(f"📄 {short_name}")
            else:
                self.lbl_pdf_path.setText(f"📄 {len(file_names)} PDFs selected")

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg)")
        if file_name:
            self.query_path = file_name
            short_name = file_name.split("/")[-1]
            self.lbl_img_path.setText(f"🖼 {short_name}")
    def reset_search(self):
        """Clear all selections, status messages, and result image."""
        self.query_path = ""
        self.pdf_paths = []
        self.lbl_pdf_path.setText("No PDFs selected")
        self.lbl_img_path.setText("No Image selected")
        self.lbl_status.setText("")
        self.lbl_status.setStyleSheet("")
        self.lbl_result_image.clear()
        self.lbl_result_image.effect.setOpacity(0.0)
        self.btn_search.setEnabled(True)


    def run_search(self):
        if not self.query_path or not self.pdf_paths:
            self.lbl_status.setText("⚠️ Please select at least one PDF and an Image first.")
            self.lbl_status.setStyleSheet("color: #f38ba8; font-weight: bold;")
            return

        if len(self.pdf_paths) == 1:
            self.lbl_status.setText("🔍 Scanning document... Please wait.")
        else:
            self.lbl_status.setText(f"🔍 Scanning {len(self.pdf_paths)} documents... Please wait.")
            
        self.lbl_status.setStyleSheet("color: #f9e2af; font-weight: bold;")
        self.lbl_result_image.effect.setOpacity(0.0)
        self.lbl_result_image.clear()
        
        self.btn_search.setEnabled(False)
        QApplication.processEvents()

        result = find_similar_pdf_page(self.query_path, self.pdf_paths)
        
        self.btn_search.setEnabled(True)

        if result:
            pdf_name, page_num, matches_count, best_img_path, result_pdf_path = result
            self.lbl_status.setText(f"✅ Found in '{pdf_name}' on Page {page_num}! (Features: {matches_count})")
            self.lbl_status.setStyleSheet("color: #a6e3a1; font-weight: bold; font-size: 16px;")
            
            if best_img_path:
                pixmap = QPixmap(best_img_path)
                scaled_pixmap = pixmap.scaled(self.result_frame.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.lbl_result_image.setPixmap(scaled_pixmap)
                self.lbl_result_image.fade_in()
        else:
            self.lbl_status.setText("❌ No match found in any of the selected PDFs.")
            self.lbl_status.setStyleSheet("color: #f38ba8; font-weight: bold;")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Dashboard()
    window.show()
    sys.exit(app.exec_())