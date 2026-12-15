"""PyInstaller 打包入口：启动 newsig 交付工作台桌面版。"""
import sys

from newsig.app import main

if __name__ == "__main__":
    sys.exit(main())
