"""
AI Detection Studio - English Version Launcher
This script launches the English version of AI Detection Studio
"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the English version
if __name__ == '__main__':
    from main_en_simple import *
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
