"""
Build script for creating both Chinese and English versions of AI Detection Studio
"""
import os
import subprocess
import shutil

def build_version(script_name, exe_name, icon_path=None):
    """
    Build an executable from a Python script
    
    Args:
        script_name: The Python script to build
        exe_name: The desired name for the executable (without .exe)
        icon_path: Optional path to icon file
    """
    print(f"\n{'='*60}")
    print(f"Building {exe_name}...")
    print(f"{'='*60}\n")
    
    # PyInstaller command
    cmd = [
        'pyinstaller',
        '--onefile',  # Single exe file
        '--windowed',  # No console window
        '--name', exe_name,
        '--add-data', 'languages.json;.',  # Include language file
    ]
    
    # Add icon if provided
    if icon_path and os.path.exists(icon_path):
        cmd.extend(['--icon', icon_path])
    
    # Add the script
    cmd.append(script_name)
    
    # Run PyInstaller
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✓ {exe_name}.exe built successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error building {exe_name}:")
        print(e.stderr)
        return False

def main():
    print("=" * 60)
    print("AI Detection Studio - Build Script")
    print("Building both Chinese and English versions")
    print("=" * 60)
    
    # Clean previous builds
    print("\nCleaning previous builds...")
    for folder in ['build', 'dist', '__pycache__']:
        if os.path.exists(folder):
            shutil.rmtree(folder)
            print(f"  Removed {folder}/")
    
    # Remove old spec files
    for spec_file in ['AI_Detection_Studio_CN.spec', 'AI_Detection_Studio_EN.spec']:
        if os.path.exists(spec_file):
            os.remove(spec_file)
            print(f"  Removed {spec_file}")
    
    print("\n" + "=" * 60)
    
    # Build Chinese version (using original main.py)
    success_cn = build_version('main.py', 'AI_Detection_Studio_CN')
    
    # Build English version (using main_en.py launcher)
    success_en = build_version('main_en.py', 'AI_Detection_Studio_EN')
    
    # Summary
    print("\n" + "=" * 60)
    print("Build Summary:")
    print("=" * 60)
    print(f"Chinese Version (AI_Detection_Studio_CN.exe): {'✓ Success' if success_cn else '✗ Failed'}")
    print(f"English Version (AI_Detection_Studio_EN.exe): {'✓ Success' if success_en else '✗ Failed'}")
    
    if success_cn and success_en:
        print("\n✓ All builds completed successfully!")
        print(f"\nExecutables location: {os.path.join(os.getcwd(), 'dist')}")
        print("\nNote: Don't forget to copy languages.json to the same folder as the executables!")
    else:
        print("\n⚠ Some builds failed. Please check the error messages above.")
    
    print("=" * 60)

if __name__ == '__main__':
    main()
