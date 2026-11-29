# Family link, live location and SOS: one-time setup (about 5 minutes)

Marg can share the user's live location with family, let family send a walking destination or a spoken message, and send an SOS.
This needs a small free cloud database. Marg uses Google Firebase Realtime Database (free "Spark" plan is plenty).
You do this once. After that the app needs nothing else.

## 1. Create the database
1. Go to https://console.firebase.google.com and sign in with a Google account.
2. Click **Create a project**, give it a name (for example `marg-family`), turn **Google Analytics off**, click **Create**.
3. In the left menu open **Build, then Realtime Database**, click **Create Database**.
4. Choose the location **Singapore (asia-southeast1)** (closest to India). Choose **Start in locked mode**. Click **Enable**.
5. Open the **Rules** tab, delete everything there, paste exactly this, and click **Publish**:

```
{
  "rules": {
    ".read": false,
    ".write": false,
    "pairs": {
      "$code": {
        ".read": "$code.length >= 20",
        ".write": "$code.length >= 20",
        "loc": { ".validate": "newData.hasChildren(['lat','lng','t'])" }
      }
    }
  }
}
```
6. Open the **Data** tab. At the top you see the database address, like
   `https://marg-family-default-rtdb.asia-southeast1.firebasedatabase.app`. Copy it.

## 2. Connect the Marg app
1. In Marg open **Settings, then Family and navigation**.
2. Paste the address into **Cloud database address**. Tap **Create family link**.
3. Tap **Share link** (or **Copy link**) and send it to your family on WhatsApp.
4. Turn on **Share my location with family**. Allow location when the phone asks.
5. Family opens the link on their phone or computer. They see the map, can send a destination, send a spoken message, and see SOS alerts.

## How it works for the user
- **Share my location** sends the position every 5 seconds while walking and every 15 seconds when still, plus battery and whether guiding is on.
- **Go to a place:** type or speak a place with the city ("Deccan Gymkhana bus stop, Pune") and tap **Find and go**. Marg speaks turn by turn: "In 100 metres, turn right onto ...". Obstacle warnings always come first and navigation never talks over them.
- **Family sends a destination:** the phone says "Your family sent a destination ..." and starts guiding. Family can cancel it.
- **SOS:** press and hold the SOS button for about 1.2 seconds. The phone sends the position to family, repeats it every 5 seconds until family taps "I have seen it", then says "Your family has seen your S O S".

## Honest limits
- It works while the Marg page is open and the screen is on (the app asks the phone to keep the screen awake). If the phone locks, the browser can pause location sharing. Keep the phone unlocked, plugged in when possible. A native Android app would fix this.
- The family page only alarms while it is open. It cannot wake a closed phone (that needs a push-notification server). Family must also be able to phone the user.
- Location is only as good as phone GPS: 5 to 15 metres outdoors, much worse indoors and between tall buildings.
- Walking directions come from OpenStreetMap, which misses some lanes, shortcuts and construction in India. Treat directions as a hint.
- Privacy: **anyone who has the family link can see the live location.** Share it only with people you trust. Use **New secret link** in the app if it leaks or someone should lose access. Turning sharing off deletes the last location from the database. Firebase is run by Google; the data is stored in your own Firebase project.
- Free Firebase limits (about 1 GB stored and 10 GB per month of downloads) are far more than this uses. If someone polls many viewers at once you could hit them.
- Place search and routing use free shared community servers (OpenStreetMap Nominatim and FOSSGIS OSRM). They can be slow, rate-limited or down. For heavy use, a paid routing service is better.
