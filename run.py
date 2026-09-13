"""
MobiTicket Demand Prediction Platform Launcher
Run: python run.py
"""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from app import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    print("\n" + "=" * 60)
    print("  🚌  MobiTicket Transport Demand Prediction Platform")
    print("=" * 60 + "\n")
    print(f"🌐 Application running at: http://localhost:{port}/")
    print("   Open in your browser to simulate ride demand and explore metrics.\n")
    app.run(debug=False, host="0.0.0.0", port=port)
