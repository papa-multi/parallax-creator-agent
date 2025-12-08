"""
Discord Twitter link ingester for the Qwen3-4B Agent.
Supports both old and new variable names for backward compatibility.
"""

import csv
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple
from dotenv import load_dotenv

import requests

# Load environment variables from .env file
load_dotenv()

TWITTER_PATTERNS = [
    r"https?://(?:www\.)?twitter\.com/(\w+)(?:/status/\d+)?/?",
    r"https?://(?:www\.)?x\.com/(\w+)(?:/status/\d+)?/?",
    r"https?://(?:www\.)?t\.co/\w+",
]


def get_config():
    """Get configuration with backward compatibility"""
    # Try new names first, then fall back to old names
    token = os.getenv("DISCORD_USER_TOKEN") or os.getenv("DISCORD_TOKEN")
    channel_id = os.getenv("DISCORD_CHANNEL_ID") or os.getenv("DISCORD_THREAD_ID")
    
    return token, channel_id


def get_twitter_links_from_messages(
    token: str, channel_id: str, message_count: int = 50
) -> Tuple[list, list, list]:
    """Fetch messages and extract Twitter links"""
    headers = {"Authorization": token}
    url = f"https://discord.com/api/v9/channels/{channel_id}/messages?limit={message_count}"

    print(f"🚀 Fetching last {message_count} messages from channel/thread {channel_id}...")
    
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except requests.exceptions.RequestException as e:
        print(f"❌ Network error: {e}")
        return [], [], []
    
    if resp.status_code != 200:
        print(f"❌ Discord API error: {resp.status_code}")
        
        if resp.status_code == 401:
            print("🔑 Authentication failed. Check your token in .env file")
        elif resp.status_code == 403:
            print("🚫 Access denied. Make sure you have access to this channel")
        elif resp.status_code == 404:
            print("❓ Channel/thread not found. Check channel ID in .env")
        
        return [], [], []

    messages = resp.json() or []
    print(f"✅ Fetched {len(messages)} messages")

    all_messages = []
    twitter_links = []
    twitter_users = []

    for msg in messages:
        content = msg.get("content", "")
        author = msg.get("author", {}) or {}
        username = author.get("username", "Unknown")
        user_id = author.get("id", "Unknown")
        message_id = msg.get("id", "")
        timestamp = msg.get("timestamp", "")

        found_links = []
        found_users = []
        for pattern in TWITTER_PATTERNS:
            for match in re.finditer(pattern, content, re.IGNORECASE):
                full_url = match.group(0)
                if full_url.lower().startswith(("http://", "https://")):
                    found_links.append(full_url)
                if "twitter.com/" in full_url or "x.com/" in full_url:
                    parts = full_url.rstrip("/").split("/")
                    if len(parts) >= 4:
                        potential_user = parts[3]
                        if potential_user and not potential_user.startswith("status"):
                            found_users.append(potential_user.lower())

        if not found_links:
            continue

        twitter_links.extend(found_links)
        twitter_users.extend(found_users)
        all_messages.append(
            {
                "discord_username": f"{username}#{author.get('discriminator', '0000')}",
                "discord_user_id": user_id,
                "message_id": message_id,
                "timestamp": timestamp,
                "twitter_links": found_links,
                "twitter_users": list(dict.fromkeys(found_users)),
                "message_content": content[:200] + "..." if len(content) > 200 else content,
            }
        )

    twitter_links = list(dict.fromkeys(twitter_links))
    twitter_users = list(dict.fromkeys(twitter_users))
    
    return all_messages, twitter_links, twitter_users


def export_csvs(output_dir: Path, all_messages: list, twitter_links: list, twitter_users: list) -> None:
    """Export data to CSV files"""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())

    # File 1: All messages with Twitter links
    msgs_path = output_dir / f"twitter_links_messages_{ts}.csv"
    with msgs_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "discord_username",
                "discord_user_id",
                "timestamp",
                "twitter_links_count",
                "twitter_links",
                "twitter_users",
                "message_preview",
            ]
        )
        for msg in all_messages:
            writer.writerow(
                [
                    msg["discord_username"],
                    msg["discord_user_id"],
                    msg["timestamp"],
                    len(msg["twitter_links"]),
                    "; ".join(msg["twitter_links"]),
                    "; ".join(msg["twitter_users"]),
                    msg["message_content"],
                ]
            )

    # File 2: Unique Twitter links
    links_path = output_dir / f"unique_twitter_links_{ts}.csv"
    with links_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["twitter_link", "type"])
        for link in twitter_links:
            link_type = (
                "profile" if ("twitter.com/" in link or "x.com/" in link) and "/status/" not in link else "tweet"
            )
            writer.writerow([link, link_type])

    # File 3: Unique Twitter users
    users_path = output_dir / f"unique_twitter_users_{ts}.csv"
    with users_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["twitter_username", "profile_url"])
        for user in twitter_users:
            writer.writerow([user, f"https://twitter.com/{user}"])

    print(f"\n💾 Exported files:")
    print(f"  1. {msgs_path.name}")
    print(f"  2. {links_path.name}")
    print(f"  3. {users_path.name}")


def push_links_to_agent(agent_url: str, links: List[str], source: str, notes: str | None = None) -> None:
    """Push extracted links to agent API"""
    if not agent_url:
        print("⚠️  AGENT_INGEST_URL not set; skipping agent push")
        return
    if not links:
        print("ℹ️  No links to push")
        return

    payload = {"links": links, "source": source}
    if notes:
        payload["notes"] = notes

    try:
        resp = requests.post(agent_url, json=payload, timeout=12)
        if resp.status_code >= 400:
            print(f"❌ Agent ingest error {resp.status_code}: {resp.text[:200]}")
            return
        
        data = resp.json()
        print(
            f"✅ Pushed {len(links)} link(s) to agent "
            f"(added={data.get('added', '?')}, total_cached={data.get('total_cached', '?')})"
        )
    except Exception as exc:
        print(f"❌ Failed to push links to agent: {exc}")


def validate_token(token: str) -> bool:
    """Validate Discord user token"""
    headers = {"Authorization": token}
    try:
        resp = requests.get("https://discord.com/api/v9/users/@me", headers=headers, timeout=10)
        if resp.status_code == 200:
            user_data = resp.json()
            print(f"✅ Token validated for: {user_data.get('username', 'Unknown')}#{user_data.get('discriminator', '0000')}")
            return True
        else:
            print(f"❌ Token validation failed (Status: {resp.status_code})")
            return False
    except Exception as e:
        print(f"❌ Token validation error: {e}")
        return False


def check_env_file():
    """Check if .env file exists and has required variables (with backward compatibility)"""
    env_path = Path(".env")
    if not env_path.exists():
        print("❌ .env file not found!")
        print("   Create a .env file with the following variables:")
        print("   DISCORD_TOKEN=your_user_token_here")
        print("   DISCORD_THREAD_ID=your_channel_id_here")
        print("   (or use new names: DISCORD_USER_TOKEN and DISCORD_CHANNEL_ID)")
        return False
    
    # Check for either old or new variable names
    token = os.getenv("DISCORD_USER_TOKEN") or os.getenv("DISCORD_TOKEN")
    channel_id = os.getenv("DISCORD_CHANNEL_ID") or os.getenv("DISCORD_THREAD_ID")
    
    if not token:
        print("❌ Missing token variable!")
        print("   Add either DISCORD_USER_TOKEN or DISCORD_TOKEN to your .env file")
        return False
    
    if not channel_id:
        print("❌ Missing channel ID variable!")
        print("   Add either DISCORD_CHANNEL_ID or DISCORD_THREAD_ID to your .env file")
        return False
    
    return True


def main():
    print("=" * 60)
    print("📱 Discord Twitter Link Extractor")
    print("=" * 60)
    
    # Check .env file
    if not check_env_file():
        sys.exit(1)
    
    # Get configuration with backward compatibility
    token = os.getenv("DISCORD_USER_TOKEN") or os.getenv("DISCORD_TOKEN")
    channel_id = os.getenv("DISCORD_CHANNEL_ID") or os.getenv("DISCORD_THREAD_ID")
    
    # Optional variables
    message_count = int(os.getenv("DISCORD_MESSAGE_COUNT", "50"))
    agent_url = os.getenv("AGENT_INGEST_URL", "http://localhost:3005/api/twitter-links")
    export_dir = os.getenv("DISCORD_EXPORT_DIR", "./twitter_exports")
    
    # Show which variables are being used
    print(f"📋 Configuration:")
    print(f"   • Token from: {'DISCORD_USER_TOKEN' if os.getenv('DISCORD_USER_TOKEN') else 'DISCORD_TOKEN'}")
    print(f"   • Channel ID from: {'DISCORD_CHANNEL_ID' if os.getenv('DISCORD_CHANNEL_ID') else 'DISCORD_THREAD_ID'}")
    print(f"   • Channel ID: {channel_id}")
    print(f"   • Messages to scan: {message_count}")
    print(f"   • Agent URL: {agent_url}")
    print(f"   • Export directory: {export_dir}")
    print("-" * 60)
    
    # Validate token
    print("🔑 Validating Discord token...")
    if not validate_token(token):
        print("\n⚠️  Token validation failed!")
        print("   Possible reasons:")
        print("   1. Token expired or invalid")
        print("   2. Account needs re-authentication")
        print("   3. 2FA required")
        print("\n   Check your token in .env file")
        
        continue_anyway = input("\nContinue anyway? (y/n): ").lower().strip()
        if continue_anyway != 'y':
            sys.exit(1)
    
    output_dir = Path(export_dir)
    
    # Extract Twitter links
    all_messages, twitter_links, twitter_users = get_twitter_links_from_messages(
        token, channel_id, message_count=message_count
    )
    
    # Display results
    print("\n" + "=" * 60)
    print("📊 EXTRACTION RESULTS")
    print("=" * 60)
    print(f"   • Messages analyzed: {message_count}")
    print(f"   • Messages with Twitter links: {len(all_messages)}")
    print(f"   • Unique Twitter links: {len(twitter_links)}")
    print(f"   • Unique Twitter users: {len(twitter_users)}")
    
    if twitter_links:
        print("\n🔗 Sample links found:")
        for i, link in enumerate(twitter_links[:5], 1):
            print(f"   {i}. {link}")
        if len(twitter_links) > 5:
            print(f"   ... and {len(twitter_links) - 5} more")
    
    # Export and push
    if twitter_links:
        # Export to CSV
        export_csvs(output_dir, all_messages, twitter_links, twitter_users)
        
        # Push to agent
        push_links_to_agent(
            agent_url, 
            twitter_links, 
            source="discord_user_bot", 
            notes=f"channel_id={channel_id}, messages={len(all_messages)}"
        )
    else:
        print("\n❌ No Twitter links found in the messages")
        
        # Show sample messages if no links found
        if messages := all_messages[:3]:
            print("\n📝 Sample messages (no Twitter links detected):")
            for msg in messages:
                print(f"   • {msg['discord_username']}: {msg['message_content'][:80]}...")
    
    print("\n" + "=" * 60)
    print("✅ Extraction complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
