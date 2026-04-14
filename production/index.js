import express from "express";
import fetch from "node-fetch";
import cors from "cors";

const app = express();
app.use(cors());

app.get("/proxy", async (req, res) => {
  const url = req.query.url;
  try {
    const response = await fetch(url);
    const buffer = await response.arrayBuffer();
    
    const contentType = response.headers.get('content-type');
    if (contentType) {
      res.set("Content-Type", contentType);
    }
    res.send(Buffer.from(buffer));
  } catch (err) {
    res.status(500).send("Error fetching proxy URL");
  }
});

app.listen(3000, () => console.log("Proxy running on http://localhost:3000"));