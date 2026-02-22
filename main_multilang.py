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


class LanguageManager:
    """语言管理器，负责加载和切换语言"""
    def __init__(self, default_lang='zh_CN'):
        self.current_lang = default_lang
        self.translations = {}
        self.load_translations()
    
    def load_translations(self):
        """从JSON文件加载翻译"""
        try:
            with open('languages.json', 'r', encoding='utf-8') as f:
                self.translations = json.load(f)
        except Exception as e:
            print(f"加载语言文件失败: {e}")
            self.translations = {}
    
    def set_language(self, lang_code):
        """设置当前语言"""
        if lang_code in self.translations:
            self.current_lang = lang_code
            return True
        return False
    
    def get(self, key, **kwargs):
        """获取翻译文本，支持格式化参数"""
        text = self.translations.get(self.current_lang, {}).get(key, key)
        if kwargs:
            try:
                return text.format(**kwargs)
            except Exception:
                return text
        return text
    
    def get_current_language(self):
        """获取当前语言代码"""
        return self.current_lang


class GradientWidget(QWidget):
    def paintEvent(self, event):
        painter = QPainter(self)
        # 现代渐变背景 - 深蓝到浅蓝
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0, QColor(45, 52, 71))     # 深蓝灰
        gradient.setColorAt(0.5, QColor(56, 66, 95))   # 中蓝
        gradient.setColorAt(1, QColor(67, 80, 119))    # 浅蓝灰
        painter.fillRect(self.rect(), gradient)


class MainWindow(QMainWindow):
    def __init__(self, lang='en_US'):
        super().__init__()

        # 初始化语言管理器
        self.lang_manager = LanguageManager(lang)
        
        # 先初始化必要的属性
        self.model = None
        self.result = None
        self.con = 0.25  # 置信度阈值
        self.bbox_info = []  # 保存检测框的详细信息
        self.model_paths = {}  # 保存模型路径 {显示名称: 文件路径}
        self.current_image_path = None  # 当前检测的图片路径
        self.current_annotated_image = None  # 当前标注后的图片
        self.load_saved_models()  # 加载已保存的模型列表
        
        # 然后创建UI界面
        self.xiaolian_ui()

    def darken_color(self, color):
        """使颜色变深"""
        color_map = {
            "#4CAF50": "#45a049",
            "#2196F3": "#1976D2", 
            "#f44336": "#d32f2f",
            "#FF9800": "#F57C00"
        }
        return color_map.get(color, color)
    
    def lighten_color(self, color):
        """使颜色变浅"""
        color_map = {
            "#4CAF50": "#66BB6A",
            "#2196F3": "#42A5F5",
            "#f44336": "#EF5350",
            "#FF9800": "#FFB74D"
        }
        return color_map.get(color, color)

    def xiaolian_ui(self):
        self.resize(1100, 850)  # 增加默认高度，给检测信息更多空间
        self.setMinimumSize(1100, 750)  # 保持最小尺寸
        # 移除最大尺寸限制，允许用户调整窗口大小
        self.setWindowTitle(self.lang_manager.get('window_title'))
        
        # 设置窗口样式
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2D3748,
                    stop:1 #4A5568);
            }
        """)

        # 主布局
        main_widget = GradientWidget()
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)  # 减小边距
        main_layout.setSpacing(10)  # 减小间距

        # ===== 左侧控制面板 =====
        left_panel = QWidget()
        left_panel.setMaximumWidth(240)  # 适当缩小左侧面板宽度
        left_panel.setMinimumWidth(240)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(10)

        # 现代化Logo
        logo = QLabel()
        logo.setText(self.lang_manager.get('logo_text'))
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

        # 操作面板
        btn_group = QGroupBox(self.lang_manager.get('control_panel'))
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
        
        # 模型选择标签
        model_label = QLabel(self.lang_manager.get('model_label'))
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
        # 添加右键菜单功能
        self.model_combo.setContextMenuPolicy(Qt.CustomContextMenu)
        self.model_combo.customContextMenuRequested.connect(self.show_model_context_menu)
        btn_layout.addWidget(self.model_combo)
        
        # 功能按钮
        buttons = [
            ("🖼️ 图片检测", self.select_image, "#4CAF50"),
            ("📁 批量检测", self.batch_detect, "#2196F3"),
            ("💾 保存结果", self.save_single_result, "#FF9800"),
            ("⏹️ 停止", self.stop_detect, "#f44336")
        ]
        for text, slot, color in buttons:
            btn = QPushButton(text)
            btn.setFixedHeight(38)  # 减小按钮高度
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
        
        # 添加一些间距
        btn_layout.addSpacing(10)
        btn_group.setLayout(btn_layout)
        left_layout.addWidget(btn_group)

        # 检测信息面板
        status_group = QGroupBox("📊 检测信息")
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
        self.output_text.setMinimumHeight(450)  # 增加最小高度
        self.output_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)  # 允许扩展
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
        
        # 让检测信息面板占用剩余空间
        left_layout.addWidget(status_group, 1)

        # 退出按钮
        exit_btn = QPushButton("🚪 退出系统")
        exit_btn.setFixedHeight(35)  # 减小退出按钮高度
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

        # ===== 右侧显示区域 =====
        right_panel = QWidget()
        right_layout = QHBoxLayout(right_panel)  # 水平布局（左右两列）
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)  # 减小间距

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
            layout.setSpacing(0)  # 移除标题栏和图像区域之间的间距

            # 现代化标题栏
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
            layout.addWidget(title_bar, 1)  # 标题栏权重为1

            # 图像显示区域容器
            img_container = QWidget()
            img_container_layout = QVBoxLayout(img_container)
            img_container_layout.setContentsMargins(5, 0, 5, 5)  # 保留少量边距
            img_container_layout.setSpacing(0)
            
            # 图像显示区域
            img_label = QLabel()
            img_label.setAlignment(Qt.AlignCenter)
            # 移除尺寸限制，让标签填满容器
            img_label.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 rgba(40, 50, 70, 200),
                        stop:1 rgba(60, 80, 120, 200));
                    border: none;  /* 移除边框，使用父容器的边框 */
                    border-radius: 0 0 18px 18px;  /* 只保留底部圆角，与标题栏配合 */
                    color: rgba(255, 255, 255, 150);
                    font-size: 18px;
                    font-weight: bold;
                    font-family: 'Microsoft YaHei';
                }
            """)
            img_label.setText("等待图像...")
            
            img_container_layout.addWidget(img_label, 1)  # 让图像标签填满容器
            layout.addWidget(img_container, 3)  # 图像容器权重为3

            return box, img_label

        # 创建左右两列的布局
        # 左列
        left_column = QWidget()
        left_column_layout = QVBoxLayout(left_column)
        left_column_layout.setContentsMargins(0, 0, 0, 0)
        left_column_layout.setSpacing(0)
        
        # 左列的图像显示框
        self.cam_box, self.label1 = create_display("原始图像", "📷")
        left_column_layout.addWidget(self.cam_box)
        
        # 右列
        right_column = QWidget()
        right_column_layout = QVBoxLayout(right_column)
        right_column_layout.setContentsMargins(0, 0, 0, 0)
        right_column_layout.setSpacing(0)
        
        # 右列的图像显示框
        self.result_box, self.label2 = create_display("检测结果", "🎯")
        right_column_layout.addWidget(self.result_box)
        
        # 将两列添加到主布局（左右1:1）
        right_layout.addWidget(left_column, 1)
        right_layout.addWidget(right_column, 1)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
        self.setCentralWidget(main_widget)
        
        # 初始化时显示提示信息
        welcome_text = """🎉 欢迎使用 AI Detection Studio

🚀 系统已成功启动！

📝 使用指南:
  1. 🤖 选择检测模型
  2. 🖼️ 单张图片检测
  3. 📁 批量文件夹检测
  4. 💾 保存检测结果

✨ 准备就绪，开始您的智能检测之旅！"""
        self.output_text.setText(welcome_text)

    def load_saved_models(self):
        """加载已保存的模型路径"""
        try:
            if os.path.exists('models_config.json'):
                with open('models_config.json', 'r', encoding='utf-8') as f:
                    self.model_paths = json.load(f)
            else:
                self.model_paths = {}
        except Exception as e:
            print(f"加载模型配置失败: {e}")
            self.model_paths = {}
    
    def save_model_paths(self):
        """保存模型路径到文件"""
        try:
            with open('models_config.json', 'w', encoding='utf-8') as f:
                json.dump(self.model_paths, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存模型配置失败: {e}")
    
    def update_model_combo(self):
        """更新模型选择下拉框"""
        self.model_combo.clear()
        self.model_combo.addItem("请选择模型...")
        
        # 添加已保存的模型
        for model_name in self.model_paths.keys():
            self.model_combo.addItem(model_name)
        
        # 添加分割线和"添加新模型"选项
        self.model_combo.insertSeparator(self.model_combo.count())
        self.model_combo.addItem("➕ 添加新模型...")
    
    def on_model_selected(self, model_name):
        """处理模型选择"""
        if model_name == "请选择模型..." or model_name == "":
            return
        elif model_name == "➕ 添加新模型...":
            self.add_new_model()
        else:
            # 加载选中的模型
            if model_name in self.model_paths:
                model_path = self.model_paths[model_name]
                if os.path.exists(model_path):
                    self.load_model_from_path(model_path, model_name)
                else:
                    self.output_text.setText(f'模型文件不存在: {model_path}')
                    # 询问是否删除无效的模型记录
                    reply = QMessageBox.question(self, '模型文件不存在', 
                                               f'模型文件 {model_path} 不存在，是否从列表中删除？',
                                               QMessageBox.Yes | QMessageBox.No)
                    if reply == QMessageBox.Yes:
                        del self.model_paths[model_name]
                        self.save_model_paths()
                        self.update_model_combo()
    
    def add_new_model(self):
        """添加新模型"""
        model_path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", filter='*.pt')
        if model_path:
            # 获取模型显示名称
            model_name = os.path.splitext(os.path.basename(model_path))[0]
            
            # 如果名称已存在，询问是否替换
            if model_name in self.model_paths:
                reply = QMessageBox.question(self, '模型已存在', 
                                           f'模型 "{model_name}" 已存在，是否替换？',
                                           QMessageBox.Yes | QMessageBox.No)
                if reply != QMessageBox.Yes:
                    # 让用户输入新名称
                    new_name, ok = QInputDialog.getText(self, '输入模型名称', 
                                                      '请输入新的模型名称:', text=model_name)
                    if ok and new_name.strip():
                        model_name = new_name.strip()
                    else:
                        self.model_combo.setCurrentIndex(0)
                        return
            
            # 保存模型路径并加载
            self.model_paths[model_name] = model_path
            self.save_model_paths()
            self.update_model_combo()
            
            # 设置为当前选中项并加载
            index = self.model_combo.findText(model_name)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            
            self.load_model_from_path(model_path, model_name)
        else:
            # 用户取消选择，重置下拉框
            self.model_combo.setCurrentIndex(0)
    
    def load_model_from_path(self, model_path, model_name):
        """从指定路径加载模型"""
        try:
            self.model = YOLO(model_path)
            self.output_text.setText(f'模型 "{model_name}" 加载成功！\n请选择图片进行检测。')
            print(f"模型加载成功: {model_path}")
        except Exception as e:
            self.output_text.setText(f'模型 "{model_name}" 加载失败：{str(e)}')
            print(f"模型加载失败: {e}")
    
    def show_model_context_menu(self, position):
        """显示模型下拉框的右键菜单"""
        current_text = self.model_combo.currentText()
        
        # 只有选择了具体模型才显示删除选项
        if current_text and current_text != "请选择模型..." and current_text != "➕ 添加新模型..." and current_text in self.model_paths:
            context_menu = QMenu(self)
            
            # 删除模型动作
            delete_action = QAction("🗑️ 删除此模型", self)
            delete_action.triggered.connect(lambda: self.delete_model(current_text))
            context_menu.addAction(delete_action)
            
            # 重命名模型动作
            rename_action = QAction("✏️ 重命名模型", self)
            rename_action.triggered.connect(lambda: self.rename_model(current_text))
            context_menu.addAction(rename_action)
            
            context_menu.addSeparator()
            
            # 显示模型路径
            path_action = QAction(f"📁 路径: {self.model_paths[current_text]}", self)
            path_action.setEnabled(False)  # 不可点击，仅显示信息
            context_menu.addAction(path_action)
            
            # 显示菜单
            context_menu.exec_(self.model_combo.mapToGlobal(position))
    
    def delete_model(self, model_name):
        """删除选定的模型"""
        reply = QMessageBox.question(self, '确认删除', 
                                   f'确定要从列表中删除模型 "{model_name}" 吗？\n(不会删除模型文件本身)',
                                   QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            del self.model_paths[model_name]
            self.save_model_paths()
            self.update_model_combo()
            self.model_combo.setCurrentIndex(0)
            self.output_text.setText(f'模型 "{model_name}" 已从列表中删除')
    
    def rename_model(self, old_name):
        """重命名模型"""
        new_name, ok = QInputDialog.getText(self, '重命名模型', 
                                          '请输入新的模型名称:', text=old_name)
        if ok and new_name.strip() and new_name.strip() != old_name:
            new_name = new_name.strip()
            if new_name in self.model_paths:
                QMessageBox.warning(self, '重命名失败', f'模型名称 "{new_name}" 已存在！')
                return
            
            # 更新模型路径字典
            model_path = self.model_paths[old_name]
            del self.model_paths[old_name]
            self.model_paths[new_name] = model_path
            
            self.save_model_paths()
            self.update_model_combo()
            
            # 选择重命名后的模型
            index = self.model_combo.findText(new_name)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            
            self.output_text.setText(f'模型已重命名为 "{new_name}"')

    def batch_detect(self):
        """批量检测文件夹中的所有图片"""
        if self.model is None:
            self.output_text.setText('请先选择模型！')
            return
        
        # 选择输入文件夹
        input_folder = QFileDialog.getExistingDirectory(self, "选择包含图片的文件夹")
        if not input_folder:
            return
        
        # 选择输出文件夹
        output_folder = QFileDialog.getExistingDirectory(self, "选择保存检测结果的文件夹")
        if not output_folder:
            return
        
        # 获取所有图片文件
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(input_folder, ext)))
            image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
        
        if not image_files:
            self.output_text.setText('所选文件夹中没有找到图片文件！')
            return
        
        # 创建批量检测对话框
        self.show_batch_dialog(image_files, output_folder)
    
    def show_batch_dialog(self, image_files, output_folder):
        """显示批量检测进度对话框"""
        # 创建进度对话框
        self.batch_dialog = QProgressDialog("准备批量检测...", "取消", 0, len(image_files), self)
        self.batch_dialog.setWindowTitle("批量检测进度")
        self.batch_dialog.setWindowModality(Qt.WindowModal)
        self.batch_dialog.setMinimumDuration(0)
        self.batch_dialog.setFixedSize(400, 150)
        
        # 批量检测统计
        self.batch_stats = {
            'total_files': len(image_files),
            'processed_files': 0,
            'total_detections': 0,
            'failed_files': [],
            'results_summary': {}
        }
        
        # 开始批量处理
        self.process_batch_images(image_files, output_folder)
    
    def process_batch_images(self, image_files, output_folder):
        """处理批量图片"""
        self.output_text.setText(f'开始批量检测 {len(image_files)} 张图片...')
        
        # 创建输出子文件夹
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_output_dir = os.path.join(output_folder, f"batch_detection_{timestamp}")
        os.makedirs(batch_output_dir, exist_ok=True)
        
        # 创建结果保存路径
        annotated_dir = os.path.join(batch_output_dir, "annotated_images")
        os.makedirs(annotated_dir, exist_ok=True)
        
        all_detections = []
        
        for i, image_file in enumerate(image_files):
            # 检查是否取消
            if self.batch_dialog.wasCanceled():
                break
            
            try:
                # 更新进度
                self.batch_dialog.setLabelText(f"处理: {os.path.basename(image_file)} ({i+1}/{len(image_files)})")
                self.batch_dialog.setValue(i)
                QApplication.processEvents()
                
                # 读取图片
                img = cv2.imread(image_file)
                if img is None:
                    self.batch_stats['failed_files'].append(f"{image_file} - 无法读取图片")
                    continue
                
                # 进行检测
                results = self.model.predict(img, conf=self.con)
                
                # 处理检测结果
                image_detections = []
                for r in results:
                    # 处理传统边界框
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
                    
                    # 处理OBB检测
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
                
                # 保存检测结果图片
                if len(image_detections) > 0:
                    annotated_image = results[0].plot()
                    output_path = os.path.join(annotated_dir, os.path.basename(image_file))
                    cv2.imwrite(output_path, annotated_image)
                
                # 更新统计
                all_detections.extend(image_detections)
                self.batch_stats['processed_files'] += 1
                self.batch_stats['total_detections'] += len(image_detections)
                
                # 统计每个类别
                for detection in image_detections:
                    class_id = detection['class_id']
                    if class_id not in self.batch_stats['results_summary']:
                        self.batch_stats['results_summary'][class_id] = 0
                    self.batch_stats['results_summary'][class_id] += 1
                
            except Exception as e:
                self.batch_stats['failed_files'].append(f"{image_file} - {str(e)}")
        
        # 保存检测结果到JSON文件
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
        
        # 生成统计报告
        self.generate_batch_report(batch_output_dir)
        
        # 完成处理
        self.batch_dialog.setValue(len(image_files))
        self.batch_dialog.close()
        
        # 显示结果
        self.show_batch_results()
    
    def generate_batch_report(self, output_dir):
        """生成批量检测报告"""
        report_file = os.path.join(output_dir, "detection_report.txt")
        
        class_labels = {0: "stomata"}  # 可根据需要扩展
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("批量检测报告\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"置信度阈值: {self.con}\n")
            f.write(f"处理文件总数: {self.batch_stats['total_files']}\n")
            f.write(f"成功处理: {self.batch_stats['processed_files']}\n")
            f.write(f"失败文件: {len(self.batch_stats['failed_files'])}\n")
            f.write(f"检测目标总数: {self.batch_stats['total_detections']}\n\n")
            
            f.write("各类别统计:\n")
            f.write("-" * 30 + "\n")
            for class_id, count in self.batch_stats['results_summary'].items():
                label = class_labels.get(class_id, f"类别{class_id}")
                f.write(f"{label}: {count} 个\n")
            
            if self.batch_stats['failed_files']:
                f.write("\n失败文件详情:\n")
                f.write("-" * 30 + "\n")
                for failed in self.batch_stats['failed_files']:
                    f.write(f"{failed}\n")
    
    def show_batch_results(self):
        """显示批量检测结果"""
        class_labels = {0: "stomata"}
        
        result_text = "=== 批量检测完成 ===\n\n"
        result_text += f"📂 处理文件: {self.batch_stats['processed_files']}/{self.batch_stats['total_files']}\n"
        result_text += f"🎯 检测总数: {self.batch_stats['total_detections']} 个目标\n\n"
        
        if self.batch_stats['results_summary']:
            result_text += "📊 类别统计:\n"
            for class_id, count in self.batch_stats['results_summary'].items():
                label = class_labels.get(class_id, f"类别{class_id}")
                result_text += f"  {label}: {count} 个\n"
        
        if self.batch_stats['failed_files']:
            result_text += f"\n⚠️ 失败文件: {len(self.batch_stats['failed_files'])} 个\n"
        
        result_text += "\n✅ 结果已保存到输出文件夹"
        
        self.output_text.setText(result_text)

    def save_single_result(self):
        """保存单张图片检测结果"""
        if not self.bbox_info or self.current_annotated_image is None:
            self.output_text.setText('⚠️ 没有可保存的检测结果！\n请先进行图片检测。')
            return
        
        # 选择保存文件夹
        output_folder = QFileDialog.getExistingDirectory(self, "选择保存检测结果的文件夹")
        if not output_folder:
            return
        
        try:
            # 创建输出文件夹
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_name = os.path.splitext(os.path.basename(self.current_image_path))[0] if self.current_image_path else "detection"
            result_dir = os.path.join(output_folder, f"{image_name}_result_{timestamp}")
            os.makedirs(result_dir, exist_ok=True)
            
            # 保存标注后的图片
            if self.current_annotated_image is not None:
                result_image_path = os.path.join(result_dir, f"{image_name}_detected.jpg")
                cv2.imwrite(result_image_path, self.current_annotated_image)
            
            # 准备检测数据（bbox_info现在已经包含了正确的Python类型）
            detections = []
            for bbox in self.bbox_info:
                detection = {
                    'file': os.path.basename(self.current_image_path) if self.current_image_path else "unknown",
                    'class_id': bbox['class_id'],  # 已经是int类型
                    'confidence': bbox['confidence'],  # 已经是float类型
                    'bbox': bbox['bbox'],  # 已经是float列表
                    'width': bbox['width'],  # 已经是float类型
                    'height': bbox['height'],  # 已经是float类型
                    'aspect_ratio': bbox['aspect_ratio']  # 已经是float类型
                }
                detections.append(detection)
            
            # 统计信息
            class_counts = {}
            for bbox in self.bbox_info:
                class_id = bbox['class_id']  # 已经是int类型
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
            
            aspect_ratios = [bbox['aspect_ratio'] for bbox in self.bbox_info]
            
            # 保存JSON结果文件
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
            
            # 生成文本报告
            self.generate_single_report(result_dir, image_name, results_data)
            
            # 显示保存成功信息
            success_text = f"""✅ 检测结果保存成功！

📁 保存位置:
{result_dir}

📋 保存内容:
• {image_name}_detected.jpg - 标注图片
• {image_name}_detection_data.json - 检测数据
• {image_name}_report.txt - 统计报告

📊 检测统计:
• 总检测数: {len(self.bbox_info)} 个目标
• 平均置信度: {sum(bbox['confidence'] for bbox in self.bbox_info) / len(self.bbox_info):.3f}"""

            if aspect_ratios:
                success_text += f"\n• 平均长宽比: {sum(aspect_ratios) / len(aspect_ratios):.2f}"
            
            self.output_text.setText(success_text)
            
        except Exception as e:
            self.output_text.setText(f'❌ 保存失败: {str(e)}')
    
    def generate_single_report(self, output_dir, image_name, results_data):
        """生成单张图片检测报告"""
        report_file = os.path.join(output_dir, f"{image_name}_report.txt")
        
        class_labels = {0: "stomata"}  # 可根据需要扩展
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("单张图片检测报告\n")
            f.write("=" * 50 + "\n\n")
            
            # 基本信息
            f.write("📋 基本信息:\n")
            f.write("-" * 30 + "\n")
            f.write(f"图片文件: {results_data['image_info']['file_name']}\n")
            f.write(f"检测时间: {results_data['image_info']['detection_time']}\n")
            f.write(f"使用模型: {results_data['settings']['model']}\n")
            f.write(f"置信度阈值: {results_data['settings']['confidence_threshold']}\n\n")
            
            # 检测统计
            f.write("📊 检测统计:\n")
            f.write("-" * 30 + "\n")
            f.write(f"检测目标总数: {results_data['statistics']['total_detections']}\n\n")
            
            # 各类别统计
            f.write("🏷️ 类别分布:\n")
            f.write("-" * 30 + "\n")
            for class_id, count in results_data['statistics']['class_counts'].items():
                label = class_labels.get(class_id, f"类别{class_id}")
                f.write(f"{label}: {count} 个\n")
            
            # 长宽比统计
            if results_data['statistics']['aspect_ratio_stats']['min'] > 0:
                f.write("\n📏 长宽比分析:\n")
                f.write("-" * 30 + "\n")
                aspect_stats = results_data['statistics']['aspect_ratio_stats']
                f.write(f"最小长宽比: {aspect_stats['min']:.3f}\n")
                f.write(f"最大长宽比: {aspect_stats['max']:.3f}\n")
                f.write(f"平均长宽比: {aspect_stats['avg']:.3f}\n\n")
            
            # 详细检测结果
            f.write("🔍 详细检测结果:\n")
            f.write("-" * 30 + "\n")
            for i, detection in enumerate(results_data['detections'], 1):
                class_label = class_labels.get(detection['class_id'], f"类别{detection['class_id']}")
                f.write(f"目标 {i}:\n")
                f.write(f"  类别: {class_label}\n")
                f.write(f"  置信度: {detection['confidence']:.3f}\n")
                f.write(f"  位置: ({detection['bbox'][0]:.1f}, {detection['bbox'][1]:.1f}) - ({detection['bbox'][2]:.1f}, {detection['bbox'][3]:.1f})\n")
                f.write(f"  尺寸: {detection['width']:.1f} × {detection['height']:.1f}\n")
                f.write(f"  长宽比: {detection['aspect_ratio']:.3f}\n\n")

    def select_image(self):
        if self.model is None:
            self.output_text.setText('请先选择模型！')
            return
            
        self.result = None
        image_path, fileType = QFileDialog.getOpenFileName(self, "选择图片文件", filter='*.jpg *.png *.bmp')
        if image_path:
            img = cv2.imread(image_path)
            if img is not None:
                self.current_image_path = image_path  # 保存当前图片路径
                self.detect_image(img)
            else:
                self.output_text.setText('图片加载失败，请检查文件格式')
        else:
            self.output_text.setText('未选择图片文件')

    def stop_detect(self):
        self.result = None
        self.bbox_info = []  # 清空检测框信息
        self.current_image_path = None  # 清空当前图片路径
        self.current_annotated_image = None  # 清空当前标注图片
        img = cv2.cvtColor(np.zeros((580, 550), np.uint8), cv2.COLOR_BGR2RGB)
        img = QImage(img.data, img.shape[1], img.shape[0], QImage.Format_RGB888)
        self.label1.setPixmap(QPixmap.fromImage(img))
        self.label2.setPixmap(QPixmap.fromImage(img))
        # 重新显示欢迎信息
        welcome_text = """🎉 欢迎使用 AI Detection Studio

🚀 系统已成功启动！

📝 使用指南:
  1. 🤖 选择检测模型
  2. 🖼️ 单张图片检测
  3. 📁 批量文件夹检测
  4. 💾 保存检测结果

✨ 准备就绪，开始您的智能检测之旅！"""
        self.output_text.setText(welcome_text)

    def close(self):
        exit()

    def detect_image(self, img):
        if self.model is not None:
            self.output_text.setText('正在进行检测...')
            frame = img
            
            results = self.model.predict(frame, conf=self.con)
            
            # 保存检测框详细信息
            self.bbox_info = []
            for r in results:
                # 处理传统边界框 (YOLO检测)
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
                
                # 处理有向边界框 (OBB检测)
                elif r.obb is not None and len(r.obb) > 0:
                    classes = r.obb.cls.cpu().numpy().astype(int)
                    confidences = r.obb.conf.cpu().numpy()
                    
                    # 尝试获取边界框坐标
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
                        # 从OBB数据计算边界框
                        obb_data = r.obb.data.cpu().numpy()
                        for j in range(len(obb_data)):
                            try:
                                obb_points = obb_data[j]
                                if len(obb_points) >= 8:  # 4个点坐标格式
                                    x_coords = obb_points[::2]
                                    y_coords = obb_points[1::2]
                                    x1, x2 = min(x_coords), max(x_coords)
                                    y1, y2 = min(y_coords), max(y_coords)
                                elif len(obb_points) >= 5:  # 中心点+宽高+角度格式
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
            # 生成并保存标注图片
            self.current_annotated_image = results[0].plot()  # 保存原始BGR格式用于保存
            annotated_image_rgb = cv2.cvtColor(self.current_annotated_image, cv2.COLOR_BGR2RGB)  # 转换为RGB用于显示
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
        
        # 不限制类别范围，统计所有检测到的类别
        detected_classes = []
        aspect_ratios = []
        total_boxes = 0
        
        # 统计各类别数量、长宽比和总框数
        for bbox in self.bbox_info:
            class_id = bbox['class_id']
            detected_classes.append(class_id)
            aspect_ratios.append(bbox['aspect_ratio'])
            total_boxes += 1
        
        class_counts = Counter(detected_classes)
        class_counts_dic = dict(class_counts)
        
        # 计算长宽比统计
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
            self.output_text.setText('暂无检测结果')
            return
        
        # 类别标签映射
        class_labels = {
            0: "stomata"  # 气孔
        }
        
        # 构建输出字符串
        output_string = "=== 检测结果统计 ===\n\n"
        
        # 显示各类别数量
        output_string += "📊 类别统计:\n"
        class_counts = stats['class_counts']
        if not class_counts:
            output_string += "  暂无检测到任何目标\n"
        else:
            for class_id, count in class_counts.items():
                label = class_labels.get(class_id, f"类别{class_id}")
                output_string += f"  {label}: {count} 个\n"
        
        # 显示总框数
        output_string += f"\n📦 检测框总数: {stats['total_boxes']} 个\n\n"
        
        # 显示长宽比信息
        if stats['aspect_ratios'] and stats['total_boxes'] > 0:
            output_string += "📏 长宽比信息:\n"
            aspect_stats = stats['aspect_ratio_stats']
            output_string += f"  最小长宽比: {aspect_stats['min']:.2f}\n"
            output_string += f"  最大长宽比: {aspect_stats['max']:.2f}\n"
            output_string += f"  平均长宽比: {aspect_stats['avg']:.2f}\n\n"
            
            # 智能显示长宽比信息
            total_boxes = len(stats['aspect_ratios'])
            max_display_boxes = 20  # 减少最多显示的检测框数量
            
            if total_boxes <= max_display_boxes:
                # 检测框数量较少时，显示所有详细信息
                output_string += "🔍 各检测框长宽比:\n"
                boxes_per_row = 5  # 增加每行显示数量，节省空间
                
                for row in range(0, total_boxes, boxes_per_row):
                    row_text = "  "
                    for col in range(min(boxes_per_row, total_boxes - row)):
                        i = row + col
                        ratio = stats['aspect_ratios'][i]
                        row_text += f"框{i+1}:{ratio:.2f} "
                    output_string += row_text + "\n"
            else:
                # 检测框数量过多时，只显示前10个和后5个
                output_string += f"🔍 检测框长宽比 (显示前10个和后5个，共{total_boxes}个):\n"
                
                # 显示前10个
                output_string += "  前10个: "
                for i in range(min(10, total_boxes)):
                    ratio = stats['aspect_ratios'][i]
                    output_string += f"框{i+1}:{ratio:.2f} "
                    if (i + 1) % 5 == 0:  # 每5个换行
                        output_string += "\n         "
                output_string += "\n"
                
                if total_boxes > 15:
                    output_string += "  ... (中间省略) ...\n"
                    
                    # 显示后5个
                    output_string += "  后5个:  "
                    start_idx = max(10, total_boxes - 5)
                    for i in range(start_idx, total_boxes):
                        ratio = stats['aspect_ratios'][i]
                        output_string += f"框{i+1}:{ratio:.2f} "
                    output_string += "\n"
        else:
            output_string += "📏 暂无长宽比数据\n"
        
        self.output_text.setText(output_string)
        # 确保滚动条滚动到底部，方便查看完整内容
        cursor = self.output_text.textCursor()
        cursor.movePosition(cursor.End)
        self.output_text.setTextCursor(cursor)
        self.output_text.ensureCursorVisible()

    def closeEvent(self, event: QEvent):
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    # 默认使用英文，也可以从命令行参数获取语言设置
    lang = 'en_US'
    if len(sys.argv) > 1 and sys.argv[1] in ['zh_CN', 'en_US']:
        lang = sys.argv[1]
    window = MainWindow(lang=lang)
    window.show()
    sys.exit(app.exec())