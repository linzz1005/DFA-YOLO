"""
AI Detection Studio - English Version (Simple Approach)
This version uses a language file to replace Chinese text
"""
import cv2, sys
import numpy as np
import json
import os
import glob
from datetime import datetime
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from ultralytics import YOLO
from collections import Counter


# Load English translations
def load_translations():
    try:
        with open('languages.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('en_US', {})
    except Exception as e:
        print(f"Error loading translations: {e}")
        return {}


# Global translations
T = load_translations()


def t(key, **kwargs):
    """Get translation with optional formatting"""
    text = T.get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


class GradientWidget(QWidget):
    def paintEvent(self, event):
        painter = QPainter(self)
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0, QColor(45, 52, 71))
        gradient.setColorAt(0.5, QColor(56, 66, 95))
        gradient.setColorAt(1, QColor(67, 80, 119))
        painter.fillRect(self.rect(), gradient)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.result = None
        self.con = 0.25
        self.bbox_info = []
        self.model_paths = {}
        self.current_image_path = None
        self.current_annotated_image = None
        self.load_saved_models()
        self.xiaolian_ui()

    def darken_color(self, color):
        color_map = {
            "#4CAF50": "#45a049",
            "#2196F3": "#1976D2", 
            "#f44336": "#d32f2f",
            "#FF9800": "#F57C00"
        }
        return color_map.get(color, color)
    
    def lighten_color(self, color):
        color_map = {
            "#4CAF50": "#66BB6A",
            "#2196F3": "#42A5F5",
            "#f44336": "#EF5350",
            "#FF9800": "#FFB74D"
        }
        return color_map.get(color, color)

    def xiaolian_ui(self):
        self.resize(1100, 850)
        self.setMinimumSize(1100, 750)
        self.setWindowTitle(t('window_title'))
        
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2D3748,
                    stop:1 #4A5568);
            }
        """)

        main_widget = GradientWidget()
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Left panel
        left_panel = QWidget()
        left_panel.setMaximumWidth(240)
        left_panel.setMinimumWidth(240)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(10)

        # Logo
        logo = QLabel()
        logo.setText(t('logo_text'))
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet("""
            QLabel {
                color: #ffffff;
                font-family: 'Microsoft YaHei', 'Segoe UI', Arial;
                font-size: 16px;
                font-weight: bold;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(100, 170, 255, 150),
                    stop:1 rgba(130, 200, 255, 150));
                border-radius: 10px;
                padding: 12px;
                margin: 3px;
                border: 1px solid rgba(255, 255, 255, 100);
            }
        """)
        left_layout.addWidget(logo)

        # Control panel
        btn_group = QGroupBox(t('control_panel'))
        btn_group.setStyleSheet("""
            QGroupBox {
                background: rgba(255, 255, 255, 15);
                border: 2px solid rgba(100, 170, 255, 100);
                border-radius: 15px;
                margin-top: 15px;
                padding-top: 10px;
                font-family: 'Microsoft YaHei';
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 5px 15px;
                background: rgba(100, 170, 255, 180);
                color: white;
                font-weight: bold;
                font-size: 13px;
                border-radius: 8px;
                margin-top: -5px;
            }
        """)
        btn_layout = QVBoxLayout()
        
        # Model selection
        model_label = QLabel(t('model_label'))
        model_label.setStyleSheet("""
            QLabel {
                color: #ffffff;
                font-family: 'Microsoft YaHei';
                font-size: 12px;
                font-weight: bold;
                margin: 8px 5px 5px 5px;
                padding: 2px;
            }
        """)
        btn_layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.setFixedHeight(40)
        self.model_combo.setStyleSheet("""
            QComboBox {
                font-family: 'Microsoft YaHei';
                font-size: 12px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 rgba(255, 255, 255, 200),
                    stop:1 rgba(240, 248, 255, 200));
                border: 2px solid rgba(100, 170, 255, 100);
                border-radius: 10px;
                padding: 8px 12px;
                margin: 2px;
                color: #2c3e50;
                selection-background-color: rgba(100, 170, 255, 100);
            }
            QComboBox:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 rgba(255, 255, 255, 255),
                    stop:1 rgba(245, 250, 255, 255));
                border: 2px solid rgba(100, 170, 255, 150);
            }
            QComboBox:focus {
                border: 2px solid rgba(100, 170, 255, 200);
                background: rgba(255, 255, 255, 255);
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
                background: transparent;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 6px solid rgba(100, 170, 255, 150);
                margin: 2px;
            }
            QComboBox QAbstractItemView {
                background: rgba(255, 255, 255, 250);
                border: 2px solid rgba(100, 170, 255, 100);
                border-radius: 8px;
                selection-background-color: rgba(100, 170, 255, 100);
                color: #2c3e50;
            }
        """)
        self.update_model_combo()
        self.model_combo.currentTextChanged.connect(self.on_model_selected)
        self.model_combo.setContextMenuPolicy(Qt.CustomContextMenu)
        self.model_combo.customContextMenuRequested.connect(self.show_model_context_menu)
        btn_layout.addWidget(self.model_combo)
        
        # Function buttons
        buttons = [
            ("btn_image_detect", self.select_image, "#4CAF50"),
            ("btn_batch_detect", self.batch_detect, "#2196F3"),
            ("btn_save_result", self.save_single_result, "#FF9800"),
            ("btn_stop", self.stop_detect, "#f44336")
        ]
        for text_key, slot, color in buttons:
            btn = QPushButton(t(text_key))
            btn.setFixedHeight(38)
            btn.setStyleSheet(f"""
                QPushButton {{
                    font-family: 'Microsoft YaHei';
                    font-size: 13px;
                    font-weight: bold;
                    color: white;
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {color},
                        stop:1 {self.darken_color(color)});
                    border: none;
                    border-radius: 12px;
                    padding: 8px 16px;
                    margin: 3px;
                    text-align: center;
                }}
                QPushButton:hover {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {self.lighten_color(color)},
                        stop:1 {color});
                    transform: translateY(-1px);
                }}
                QPushButton:pressed {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {self.darken_color(color)},
                        stop:1 {self.darken_color(self.darken_color(color))});
                    transform: translateY(1px);
                }}
            """)
            btn.clicked.connect(slot)
            btn_layout.addWidget(btn)
        
        btn_layout.addSpacing(10)
        btn_group.setLayout(btn_layout)
        left_layout.addWidget(btn_group)

        # Status group
        status_group = QGroupBox(t('detection_info'))
        status_group.setStyleSheet("""
            QGroupBox {
                background: rgba(255, 255, 255, 15);
                border: 2px solid rgba(100, 170, 255, 100);
                border-radius: 15px;
                margin-top: 15px;
                padding-top: 10px;
                font-family: 'Microsoft YaHei';
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 5px 15px;
                background: rgba(100, 170, 255, 180);
                color: white;
                font-weight: bold;
                font-size: 13px;
                border-radius: 8px;
                margin-top: -5px;
            }
        """)
        status_layout = QVBoxLayout()
        
        self.output_text = QTextEdit(self)
        self.output_text.setReadOnly(True)
        self.output_text.setMinimumHeight(450)
        self.output_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.output_text.setStyleSheet("""
            QTextEdit {
                background: rgba(255, 255, 255, 220);
                border: 1px solid rgba(100, 170, 255, 80);
                border-radius: 10px;
                padding: 15px;
                font-family: 'Microsoft YaHei';
                font-size: 12px;
                color: #2c3e50;
                line-height: 1.5;
            }
            QScrollBar:vertical {
                background: rgba(240, 240, 240, 200);
                width: 18px;
                border-radius: 9px;
                border: 1px solid rgba(100, 170, 255, 100);
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(100, 170, 255, 200),
                    stop:1 rgba(130, 200, 255, 200));
                border-radius: 8px;
                min-height: 30px;
                border: 1px solid rgba(80, 150, 230, 150);
            }
            QScrollBar::handle:vertical:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(120, 190, 255, 230),
                    stop:1 rgba(150, 220, 255, 230));
                border: 1px solid rgba(60, 130, 210, 180);
            }
            QScrollBar::handle:vertical:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(80, 150, 235, 250),
                    stop:1 rgba(110, 180, 255, 250));
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                background: none;
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: rgba(220, 220, 220, 100);
            }
        """)
        
        status_layout.addWidget(self.output_text)
        status_group.setLayout(status_layout)
        left_layout.addWidget(status_group, 1)

        # Exit button
        exit_btn = QPushButton(t('btn_exit'))
        exit_btn.setFixedHeight(35)
        exit_btn.setStyleSheet("""
            QPushButton {
                font-family: 'Microsoft YaHei';
                font-size: 12px;
                font-weight: bold;
                color: white;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #e74c3c,
                    stop:1 #c0392b);
                border: none;
                border-radius: 10px;
                padding: 8px 16px;
                margin: 5px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ec7063,
                    stop:1 #e74c3c);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #c0392b,
                    stop:1 #a93226);
            }
        """)
        exit_btn.clicked.connect(self.close)
        left_layout.addWidget(exit_btn)

        # Right panel (image display)
        right_panel = QWidget()
        right_layout = QHBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        def create_display(title, icon):
            box = QWidget()
            box.setStyleSheet("""
                QWidget {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 rgba(255, 255, 255, 250),
                        stop:1 rgba(245, 250, 255, 250));
                    border: 2px solid rgba(100, 170, 255, 100);
                    border-radius: 20px;
                    margin: 5px;
                }
            """)
            layout = QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)

            title_bar = QLabel(f"{icon} {title}")
            title_bar.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 rgba(100, 170, 255, 180),
                        stop:1 rgba(130, 200, 255, 180));
                    color: white;
                    font-family: 'Microsoft YaHei';
                     font-size: 32px;
                     font-weight: bold;
                     padding: 8px 15px;
                    border-radius: 18px 18px 0 0;
                    margin: 0px;
                    text-align: center;
                }
            """)
            title_bar.setAlignment(Qt.AlignCenter)
            layout.addWidget(title_bar, 1)

            img_container = QWidget()
            img_container_layout = QVBoxLayout(img_container)
            img_container_layout.setContentsMargins(5, 0, 5, 5)
            img_container_layout.setSpacing(0)
            
            img_label = QLabel()
            img_label.setAlignment(Qt.AlignCenter)
            img_label.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 rgba(40, 50, 70, 200),
                        stop:1 rgba(60, 80, 120, 200));
                    border: none;
                    border-radius: 0 0 18px 18px;
                    color: rgba(255, 255, 255, 150);
                    font-size: 18px;
                    font-weight: bold;
                    font-family: 'Microsoft YaHei';
                }
            """)
            img_label.setText(t('waiting_image'))
            
            img_container_layout.addWidget(img_label, 1)
            layout.addWidget(img_container, 3)

            return box, img_label

        left_column = QWidget()
        left_column_layout = QVBoxLayout(left_column)
        left_column_layout.setContentsMargins(0, 0, 0, 0)
        left_column_layout.setSpacing(0)
        
        self.cam_box, self.label1 = create_display(
            t('original_image_title'),
            t('original_image')
        )
        left_column_layout.addWidget(self.cam_box)
        
        right_column = QWidget()
        right_column_layout = QVBoxLayout(right_column)
        right_column_layout.setContentsMargins(0, 0, 0, 0)
        right_column_layout.setSpacing(0)
        
        self.result_box, self.label2 = create_display(
            t('detection_result_title'),
            t('detection_result')
        )
        right_column_layout.addWidget(self.result_box)
        
        right_layout.addWidget(left_column, 1)
        right_layout.addWidget(right_column, 1)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
        self.setCentralWidget(main_widget)
        
        self.output_text.setText(t('welcome_text'))

    def load_saved_models(self):
        try:
            if os.path.exists('models_config.json'):
                with open('models_config.json', 'r', encoding='utf-8') as f:
                    self.model_paths = json.load(f)
            else:
                self.model_paths = {}
        except Exception as e:
            print(f"Failed to load model config: {e}")
            self.model_paths = {}
    
    def save_model_paths(self):
        try:
            with open('models_config.json', 'w', encoding='utf-8') as f:
                json.dump(self.model_paths, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Failed to save model config: {e}")
    
    def update_model_combo(self):
        self.model_combo.clear()
        self.model_combo.addItem(t('select_model'))
        
        for model_name in self.model_paths.keys():
            self.model_combo.addItem(model_name)
        
        self.model_combo.insertSeparator(self.model_combo.count())
        self.model_combo.addItem(t('add_new_model'))
    
    def on_model_selected(self, model_name):
        if model_name == t('select_model') or model_name == "":
            return
        elif model_name == t('add_new_model'):
            self.add_new_model()
        else:
            if model_name in self.model_paths:
                model_path = self.model_paths[model_name]
                if os.path.exists(model_path):
                    self.load_model_from_path(model_path, model_name)
                else:
                    self.output_text.setText(t('model_file_not_exist_msg', path=model_path))
                    reply = QMessageBox.question(
                        self,
                        t('model_file_not_exist'),
                        t('model_file_not_exist_msg', path=model_path),
                        QMessageBox.Yes | QMessageBox.No
                    )
                    if reply == QMessageBox.Yes:
                        del self.model_paths[model_name]
                        self.save_model_paths()
                        self.update_model_combo()
    
    def add_new_model(self):
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            t('select_model_file'),
            filter='*.pt'
        )
        if model_path:
            model_name = os.path.splitext(os.path.basename(model_path))[0]
            
            if model_name in self.model_paths:
                reply = QMessageBox.question(
                    self,
                    t('model_already_exists'),
                    t('model_already_exists_msg', name=model_name),
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply != QMessageBox.Yes:
                    new_name, ok = QInputDialog.getText(
                        self,
                        t('input_model_name'),
                        t('input_model_name_msg'),
                        text=model_name
                    )
                    if ok and new_name.strip():
                        model_name = new_name.strip()
                    else:
                        self.model_combo.setCurrentIndex(0)
                        return
            
            self.model_paths[model_name] = model_path
            self.save_model_paths()
            self.update_model_combo()
            
            index = self.model_combo.findText(model_name)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            
            self.load_model_from_path(model_path, model_name)
        else:
            self.model_combo.setCurrentIndex(0)
    
    def load_model_from_path(self, model_path, model_name):
        try:
            self.model = YOLO(model_path)
            self.output_text.setText(t('model_loaded', model_name=model_name))
            print(f"Model loaded: {model_path}")
        except Exception as e:
            self.output_text.setText(t('model_load_failed', model_name=model_name, error=str(e)))
            print(f"Model loading failed: {e}")
    
    def show_model_context_menu(self, position):
        current_text = self.model_combo.currentText()
        
        if current_text and current_text != t('select_model') and current_text != t('add_new_model') and current_text in self.model_paths:
            context_menu = QMenu(self)
            
            delete_action = QAction(t('delete_model'), self)
            delete_action.triggered.connect(lambda: self.delete_model(current_text))
            context_menu.addAction(delete_action)
            
            rename_action = QAction(t('rename_model'), self)
            rename_action.triggered.connect(lambda: self.rename_model(current_text))
            context_menu.addAction(rename_action)
            
            context_menu.addSeparator()
            
            path_action = QAction(t('model_path', path=self.model_paths[current_text]), self)
            path_action.setEnabled(False)
            context_menu.addAction(path_action)
            
            context_menu.exec_(self.model_combo.mapToGlobal(position))
    
    def delete_model(self, model_name):
        reply = QMessageBox.question(
            self,
            t('confirm_delete'),
            t('confirm_delete_msg', name=model_name),
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            del self.model_paths[model_name]
            self.save_model_paths()
            self.update_model_combo()
            self.model_combo.setCurrentIndex(0)
            self.output_text.setText(t('model_deleted', name=model_name))
    
    def rename_model(self, old_name):
        new_name, ok = QInputDialog.getText(
            self,
            t('rename_model'),
            t('input_model_name_msg'),
            text=old_name
        )
        if ok and new_name.strip() and new_name.strip() != old_name:
            new_name = new_name.strip()
            if new_name in self.model_paths:
                QMessageBox.warning(
                    self,
                    t('rename_failed'),
                    t('rename_failed_msg', name=new_name)
                )
                return
            
            model_path = self.model_paths[old_name]
            del self.model_paths[old_name]
            self.model_paths[new_name] = model_path
            
            self.save_model_paths()
            self.update_model_combo()
            
            index = self.model_combo.findText(new_name)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            
            self.output_text.setText(t('model_renamed', name=new_name))

    def batch_detect(self):
        if self.model is None:
            self.output_text.setText(t('select_model_first'))
            return
        
        input_folder = QFileDialog.getExistingDirectory(self, t('select_input_folder'))
        if not input_folder:
            return
        
        output_folder = QFileDialog.getExistingDirectory(self, t('select_output_folder'))
        if not output_folder:
            return
        
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(input_folder, ext)))
            image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
        
        if not image_files:
            self.output_text.setText(t('no_images_found'))
            return
        
        self.show_batch_dialog(image_files, output_folder)
    
    def show_batch_dialog(self, image_files, output_folder):
        self.batch_dialog = QProgressDialog(
            t('batch_detection_preparing'),
            t('batch_detection_cancel'),
            0, len(image_files), self
        )
        self.batch_dialog.setWindowTitle(t('batch_detection_title'))
        self.batch_dialog.setWindowModality(Qt.WindowModal)
        self.batch_dialog.setMinimumDuration(0)
        self.batch_dialog.setFixedSize(400, 150)
        
        self.batch_stats = {
            'total_files': len(image_files),
            'processed_files': 0,
            'total_detections': 0,
            'failed_files': [],
            'results_summary': {}
        }
        
        self.process_batch_images(image_files, output_folder)
    
    def process_batch_images(self, image_files, output_folder):
        self.output_text.setText(t('batch_detection_started', count=len(image_files)))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_output_dir = os.path.join(output_folder, f"batch_detection_{timestamp}")
        os.makedirs(batch_output_dir, exist_ok=True)
        
        annotated_dir = os.path.join(batch_output_dir, "annotated_images")
        os.makedirs(annotated_dir, exist_ok=True)
        
        all_detections = []
        
        for i, image_file in enumerate(image_files):
            if self.batch_dialog.wasCanceled():
                break
            
            try:
                self.batch_dialog.setLabelText(
                    t('batch_detection_processing',
                      filename=os.path.basename(image_file),
                      current=i+1,
                      total=len(image_files))
                )
                self.batch_dialog.setValue(i)
                QApplication.processEvents()
                
                img = cv2.imread(image_file)
                if img is None:
                    self.batch_stats['failed_files'].append(f"{image_file} - Unable to read image")
                    continue
                
                results = self.model.predict(img, conf=self.con)
                
                image_detections = []
                for r in results:
                    if r.boxes is not None and len(r.boxes) > 0:
                        boxes = r.boxes.xyxy.cpu().numpy()
                        classes = r.boxes.cls.cpu().numpy().astype(int)
                        confidences = r.boxes.conf.cpu().numpy()
                        
                        for j, box in enumerate(boxes):
                            x1, y1, x2, y2 = box
                            width = x2 - x1
                            height = y2 - y1
                            aspect_ratio = width / height if height != 0 else 0
                            
                            detection = {
                                'file': os.path.basename(image_file),
                                'class_id': int(classes[j]),
                                'confidence': float(confidences[j]),
                                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                'width': float(width),
                                'height': float(height),
                                'aspect_ratio': float(aspect_ratio)
                            }
                            image_detections.append(detection)
                    
                    elif r.obb is not None and len(r.obb) > 0:
                        classes = r.obb.cls.cpu().numpy().astype(int)
                        confidences = r.obb.conf.cpu().numpy()
                        
                        if hasattr(r.obb, 'xyxy') and r.obb.xyxy is not None:
                            boxes = r.obb.xyxy.cpu().numpy()
                            for j, box in enumerate(boxes):
                                x1, y1, x2, y2 = box
                                width = x2 - x1
                                height = y2 - y1
                                aspect_ratio = width / height if height != 0 else 0
                                
                                detection = {
                                    'file': os.path.basename(image_file),
                                    'class_id': int(classes[j]),
                                    'confidence': float(confidences[j]),
                                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                    'width': float(width),
                                    'height': float(height),
                                    'aspect_ratio': float(aspect_ratio)
                                }
                                image_detections.append(detection)
                
                if len(image_detections) > 0:
                    annotated_image = results[0].plot()
                    output_path = os.path.join(annotated_dir, os.path.basename(image_file))
                    cv2.imwrite(output_path, annotated_image)
                
                all_detections.extend(image_detections)
                self.batch_stats['processed_files'] += 1
                self.batch_stats['total_detections'] += len(image_detections)
                
                for detection in image_detections:
                    class_id = detection['class_id']
                    if class_id not in self.batch_stats['results_summary']:
                        self.batch_stats['results_summary'][class_id] = 0
                    self.batch_stats['results_summary'][class_id] += 1
                
            except Exception as e:
                self.batch_stats['failed_files'].append(f"{image_file} - {str(e)}")
        
        results_file = os.path.join(batch_output_dir, "detection_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'statistics': self.batch_stats,
                'detections': all_detections,
                'settings': {
                    'confidence_threshold': self.con,
                    'input_folder': os.path.dirname(image_files[0]) if image_files else '',
                    'timestamp': timestamp
                }
            }, f, ensure_ascii=False, indent=2)
        
        self.generate_batch_report(batch_output_dir)
        
        self.batch_dialog.setValue(len(image_files))
        self.batch_dialog.close()
        
        self.show_batch_results()
    
    def generate_batch_report(self, output_dir):
        report_file = os.path.join(output_dir, "detection_report.txt")
        
        class_labels = {0: t('class_label_stomata')}
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(t('batch_report_header'))
            
            f.write(t('batch_report_time', time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
            f.write(t('batch_report_confidence', conf=self.con))
            f.write(t('batch_report_total_files', total=self.batch_stats['total_files']))
            f.write(t('batch_report_success', success=self.batch_stats['processed_files']))
            f.write(t('batch_report_failed', failed=len(self.batch_stats['failed_files'])))
            f.write(t('batch_report_total_detections', count=self.batch_stats['total_detections']))
            
            f.write(t('batch_report_category_header'))
            for class_id, count in self.batch_stats['results_summary'].items():
                label = class_labels.get(class_id, t('class_label_default', id=class_id))
                f.write(f"{label}: {count}\n")
            
            if self.batch_stats['failed_files']:
                f.write(t('batch_report_failed_header'))
                for failed in self.batch_stats['failed_files']:
                    f.write(f"{failed}\n")
    
    def show_batch_results(self):
        class_labels = {0: t('class_label_stomata')}
        
        result_text = t('batch_detection_completed',
                        processed=self.batch_stats['processed_files'],
                        total=self.batch_stats['total_files'],
                        detections=self.batch_stats['total_detections'])
        
        if self.batch_stats['results_summary']:
            result_text += t('batch_category_stats')
            for class_id, count in self.batch_stats['results_summary'].items():
                label = class_labels.get(class_id, t('class_label_default', id=class_id))
                result_text += f"  {label}: {count}\n"
        
        if self.batch_stats['failed_files']:
            result_text += t('batch_failed_files', count=len(self.batch_stats['failed_files']))
        
        result_text += t('batch_results_saved')
        
        self.output_text.setText(result_text)

    def save_single_result(self):
        if not self.bbox_info or self.current_annotated_image is None:
            self.output_text.setText(t('no_result_to_save'))
            return
        
        output_folder = QFileDialog.getExistingDirectory(self, t('select_output_folder'))
        if not output_folder:
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_name = os.path.splitext(os.path.basename(self.current_image_path))[0] if self.current_image_path else "detection"
            result_dir = os.path.join(output_folder, f"{image_name}_result_{timestamp}")
            os.makedirs(result_dir, exist_ok=True)
            
            if self.current_annotated_image is not None:
                result_image_path = os.path.join(result_dir, f"{image_name}_detected.jpg")
                cv2.imwrite(result_image_path, self.current_annotated_image)
            
            detections = []
            for bbox in self.bbox_info:
                detection = {
                    'file': os.path.basename(self.current_image_path) if self.current_image_path else "unknown",
                    'class_id': bbox['class_id'],
                    'confidence': bbox['confidence'],
                    'bbox': bbox['bbox'],
                    'width': bbox['width'],
                    'height': bbox['height'],
                    'aspect_ratio': bbox['aspect_ratio']
                }
                detections.append(detection)
            
            class_counts = {}
            for bbox in self.bbox_info:
                class_id = bbox['class_id']
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
            
            aspect_ratios = [bbox['aspect_ratio'] for bbox in self.bbox_info]
            
            results_data = {
                'image_info': {
                    'file_name': os.path.basename(self.current_image_path) if self.current_image_path else "unknown",
                    'file_path': self.current_image_path,
                    'detection_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                },
                'settings': {
                    'confidence_threshold': self.con,
                    'model': self.model_combo.currentText() if hasattr(self, 'model_combo') else "unknown"
                },
                'statistics': {
                    'total_detections': len(self.bbox_info),
                    'class_counts': class_counts,
                    'aspect_ratio_stats': {
                        'min': min(aspect_ratios) if aspect_ratios else 0,
                        'max': max(aspect_ratios) if aspect_ratios else 0,
                        'avg': sum(aspect_ratios) / len(aspect_ratios) if aspect_ratios else 0
                    }
                },
                'detections': detections
            }
            
            results_file = os.path.join(result_dir, f"{image_name}_detection_data.json")
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, ensure_ascii=False, indent=2)
            
            self.generate_single_report(result_dir, image_name, results_data)
            
            avg_conf = sum(bbox['confidence'] for bbox in self.bbox_info) / len(self.bbox_info)
            success_text = t('save_success',
                            path=result_dir,
                            name=image_name,
                            count=len(self.bbox_info),
                            conf=avg_conf)

            if aspect_ratios:
                success_text += f"\n• Average Aspect Ratio: {sum(aspect_ratios) / len(aspect_ratios):.2f}"
            
            self.output_text.setText(success_text)
            
        except Exception as e:
            self.output_text.setText(t('save_failed', error=str(e)))
    
    def generate_single_report(self, output_dir, image_name, results_data):
        report_file = os.path.join(output_dir, f"{image_name}_report.txt")
        
        class_labels = {0: t('class_label_stomata')}
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(t('single_report_header'))
            
            f.write(t('single_report_basic_info'))
            f.write(t('single_report_image_file', name=results_data['image_info']['file_name']))
            f.write(t('single_report_detection_time', time=results_data['image_info']['detection_time']))
            f.write(t('single_report_model', model=results_data['settings']['model']))
            f.write(t('single_report_confidence', conf=results_data['settings']['confidence_threshold']))
            
            f.write(t('single_report_statistics'))
            f.write(t('single_report_total_detections', count=results_data['statistics']['total_detections']))
            
            f.write(t('single_report_category'))
            for class_id, count in results_data['statistics']['class_counts'].items():
                label = class_labels.get(class_id, t('class_label_default', id=class_id))
                f.write(f"{label}: {count}\n")
            
            if results_data['statistics']['aspect_ratio_stats']['min'] > 0:
                f.write(t('single_report_aspect_ratio'))
                aspect_stats = results_data['statistics']['aspect_ratio_stats']
                f.write(t('single_report_aspect_min', value=aspect_stats['min']))
                f.write(t('single_report_aspect_max', value=aspect_stats['max']))
                f.write(t('single_report_aspect_avg', value=aspect_stats['avg']))
            
            f.write(t('single_report_detailed'))
            for i, detection in enumerate(results_data['detections'], 1):
                class_label = class_labels.get(detection['class_id'], t('class_label_default', id=detection['class_id']))
                f.write(t('single_report_target', num=i))
                f.write(t('single_report_class', label=class_label))
                f.write(t('single_report_confidence_value', value=detection['confidence']))
                f.write(t('single_report_position',
                         x1=detection['bbox'][0],
                         y1=detection['bbox'][1],
                         x2=detection['bbox'][2],
                         y2=detection['bbox'][3]))
                f.write(t('single_report_size',
                         width=detection['width'],
                         height=detection['height']))
                f.write(t('single_report_aspect_value', value=detection['aspect_ratio']))

    def select_image(self):
        if self.model is None:
            self.output_text.setText(t('select_model_first'))
            return
            
        self.result = None
        image_path, fileType = QFileDialog.getOpenFileName(
            self,
            t('select_image'),
            filter='*.jpg *.png *.bmp'
        )
        if image_path:
            img = cv2.imread(image_path)
            if img is not None:
                self.current_image_path = image_path
                self.detect_image(img)
            else:
                self.output_text.setText(t('image_load_failed'))
        else:
            self.output_text.setText(t('no_image_selected'))

    def stop_detect(self):
        self.result = None
        self.bbox_info = []
        self.current_image_path = None
        self.current_annotated_image = None
        img = cv2.cvtColor(np.zeros((580, 550), np.uint8), cv2.COLOR_BGR2RGB)
        img = QImage(img.data, img.shape[1], img.shape[0], QImage.Format_RGB888)
        self.label1.setPixmap(QPixmap.fromImage(img))
        self.label2.setPixmap(QPixmap.fromImage(img))
        self.output_text.setText(t('welcome_text'))

    def close(self):
        exit()

    def detect_image(self, img):
        if self.model is not None:
            self.output_text.setText(t('detecting'))
            frame = img
            
            results = self.model.predict(frame, conf=self.con)
            
            self.bbox_info = []
            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    classes = r.boxes.cls.cpu().numpy().astype(int)
                    confidences = r.boxes.conf.cpu().numpy()
                    
                    for j, box in enumerate(boxes):
                        x1, y1, x2, y2 = box
                        width = x2 - x1
                        height = y2 - y1
                        aspect_ratio = width / height if height != 0 else 0
                        self.bbox_info.append({
                            'class_id': int(classes[j]),
                            'bbox': [float(x) for x in box],
                            'width': float(width),
                            'height': float(height),
                            'aspect_ratio': float(aspect_ratio),
                            'confidence': float(confidences[j])
                        })
                
                elif r.obb is not None and len(r.obb) > 0:
                    classes = r.obb.cls.cpu().numpy().astype(int)
                    confidences = r.obb.conf.cpu().numpy()
                    
                    if hasattr(r.obb, 'xyxy') and r.obb.xyxy is not None:
                        boxes = r.obb.xyxy.cpu().numpy()
                        for j, box in enumerate(boxes):
                            x1, y1, x2, y2 = box
                            width = x2 - x1
                            height = y2 - y1
                            aspect_ratio = width / height if height != 0 else 0
                            self.bbox_info.append({
                                'class_id': int(classes[j]),
                                'bbox': [float(x) for x in box],
                                'width': float(width),
                                'height': float(height),
                                'aspect_ratio': float(aspect_ratio),
                                'confidence': float(confidences[j])
                            })
                    else:
                        obb_data = r.obb.data.cpu().numpy()
                        for j in range(len(obb_data)):
                            try:
                                obb_points = obb_data[j]
                                if len(obb_points) >= 8:
                                    x_coords = obb_points[::2]
                                    y_coords = obb_points[1::2]
                                    x1, x2 = min(x_coords), max(x_coords)
                                    y1, y2 = min(y_coords), max(y_coords)
                                elif len(obb_points) >= 5:
                                    cx, cy, w, h = obb_points[:4]
                                    x1, y1 = cx - w/2, cy - h/2
                                    x2, y2 = cx + w/2, cy + h/2
                                else:
                                    continue
                                
                                width = x2 - x1
                                height = y2 - y1
                                aspect_ratio = width / height if height != 0 else 0
                                self.bbox_info.append({
                                    'class_id': int(classes[j]),
                                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                    'width': float(width),
                                    'height': float(height),
                                    'aspect_ratio': float(aspect_ratio),
                                    'confidence': float(confidences[j])
                                })
                            except Exception:
                                continue
            
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height1, width1, channel1 = frame.shape
            bytesPerLine1 = 3 * width1
            qimage1 = QImage(image_rgb.data, width1, height1, bytesPerLine1, QImage.Format_RGB888)
            pixmap1 = QPixmap.fromImage(qimage1)
            self.label1.setPixmap(pixmap1.scaled(self.label1.size(), Qt.AspectRatioMode.IgnoreAspectRatio))
            
            self.current_annotated_image = results[0].plot()
            annotated_image_rgb = cv2.cvtColor(self.current_annotated_image, cv2.COLOR_BGR2RGB)
            height2, width2, channel2 = annotated_image_rgb.shape
            bytesPerLine2 = 3 * width2
            qimage2 = QImage(annotated_image_rgb.data, width2, height2, bytesPerLine2, QImage.Format_RGB888)
            pixmap2 = QPixmap.fromImage(qimage2)
            pixmap2 = pixmap2.scaled(self.label2.size(), Qt.AspectRatioMode.IgnoreAspectRatio)
            self.result = results
            self.label2.setPixmap(pixmap2)
            self.display_statistics()

    def stat(self):
        if self.result == None or not self.bbox_info:
            return None
        
        detected_classes = []
        aspect_ratios = []
        total_boxes = 0
        
        for bbox in self.bbox_info:
            class_id = bbox['class_id']
            detected_classes.append(class_id)
            aspect_ratios.append(bbox['aspect_ratio'])
            total_boxes += 1
        
        class_counts = Counter(detected_classes)
        class_counts_dic = dict(class_counts)
        
        aspect_ratio_stats = {
            'min': min(aspect_ratios) if aspect_ratios else 0,
            'max': max(aspect_ratios) if aspect_ratios else 0,
            'avg': sum(aspect_ratios) / len(aspect_ratios) if aspect_ratios else 0
        }
        
        return {
            'class_counts': class_counts_dic,
            'total_boxes': total_boxes,
            'aspect_ratios': aspect_ratios,
            'aspect_ratio_stats': aspect_ratio_stats
        }

    def display_statistics(self):
        stats = self.stat()
        if stats == None:
            self.output_text.setText(t('no_detection_result'))
            return
        
        class_labels = {
            0: t('class_label_stomata')
        }
        
        output_string = t('detection_stats_title')
        
        output_string += t('category_stats')
        class_counts = stats['class_counts']
        if not class_counts:
            output_string += t('no_target_detected')
        else:
            for class_id, count in class_counts.items():
                label = class_labels.get(class_id, t('class_label_default', id=class_id))
                output_string += f"  {label}: {count}\n"
        
        output_string += t('total_boxes', count=stats['total_boxes'])
        
        if stats['aspect_ratios'] and stats['total_boxes'] > 0:
            output_string += t('aspect_ratio_info')
            aspect_stats = stats['aspect_ratio_stats']
            output_string += t('aspect_ratio_min', value=aspect_stats['min'])
            output_string += t('aspect_ratio_max', value=aspect_stats['max'])
            output_string += t('aspect_ratio_avg', value=aspect_stats['avg'])
            
            total_boxes = len(stats['aspect_ratios'])
            max_display_boxes = 20
            
            if total_boxes <= max_display_boxes:
                output_string += t('aspect_ratio_details')
                boxes_per_row = 5
                
                for row in range(0, total_boxes, boxes_per_row):
                    row_text = "  "
                    for col in range(min(boxes_per_row, total_boxes - row)):
                        i = row + col
                        ratio = stats['aspect_ratios'][i]
                        row_text += f"Box{i+1}:{ratio:.2f} "
                    output_string += row_text + "\n"
            else:
                output_string += t('aspect_ratio_limited', total=total_boxes)
                
                output_string += t('aspect_ratio_first_10')
                for i in range(min(10, total_boxes)):
                    ratio = stats['aspect_ratios'][i]
                    output_string += f"Box{i+1}:{ratio:.2f} "
                    if (i + 1) % 5 == 0:
                        output_string += "\n         "
                output_string += "\n"
                
                if total_boxes > 15:
                    output_string += t('aspect_ratio_omitted')
                    
                    output_string += t('aspect_ratio_last_5')
                    start_idx = max(10, total_boxes - 5)
                    for i in range(start_idx, total_boxes):
                        ratio = stats['aspect_ratios'][i]
                        output_string += f"Box{i+1}:{ratio:.2f} "
                    output_string += "\n"
        else:
            output_string += t('no_aspect_ratio_data')
        
        self.output_text.setText(output_string)
        cursor = self.output_text.textCursor()
        cursor.movePosition(cursor.End)
        self.output_text.setTextCursor(cursor)
        self.output_text.ensureCursorVisible()

    def closeEvent(self, event: QEvent):
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
