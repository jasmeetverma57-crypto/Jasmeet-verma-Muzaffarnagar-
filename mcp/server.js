// ===== JASMEET AI CONNECT OAUTH SYSTEM =====

app.use(express.urlencoded({ extended: false }));

const BASE_URL = process.env.BASE_URL ||
  "https://jasmeet-verma-muzaffarnagar-r35c.onrender.com";

const oauthClients = new Map();
const oauthCodes = new Map();
const oauthTokens = new Map();

const OAUTH_PAGE = `<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jasmeet AI Connect</title>
<style>
body{background:#101522;color:white;font-family:Arial;padding:20px}
main{max-width:420px;margin:40px auto;background:#202b40;padding:25px;border-radius:18px}
input,button{width:100%;padding:14px;margin:9px 0;box-sizing:border-box;border-radius:8px}
input{background:white;color:black}
button{background:#d8b45a;border:0;font-weight:bold}
p{color:#cbd5e1}
</style>
</head>
<body>
<main>
<h2>Jasmeet AI Connect</h2>
<p>Register ya login karke Claude ko apne MCP server se authorize karo.</p>

<input id="email" type="email" placeholder="Email address">
<input id="password" type="password" placeholder="Password">

<button onclick="signup()">Create Account</button>
<button onclick="login()">Login</button>
<button onclick="approve()">Authorize Claude</button>

<p id="msg"></p>
</main>

<script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2"></script>
<script>
const sb = supabase.createClient(
  ${JSON.stringify(process.env.SUPABASE_URL || "")},
  ${JSON.stringify(process.env.SUPABASE_ANON_KEY || "")}
);

let session = null;

async function signup(){
  const email=document.getElementById("email").value;
  const password=document.getElementById("password").value;

  const {data,error}=await sb.auth.signUp({email,password});

  document.getElementById("msg").textContent =
    error ? error.message :
    "Email verification link check karo. Verify hone ke baad login karo.";

  session=data.session;
}

async function login(){
  const email=document.getElementById("email").value;
  const password=document.getElementById("password").value;

  const {data,error}=await sb.auth.signInWithPassword({email,password});

  if(error){
    document.getElementById("msg").textContent=error.message;
    return;
  }

  session=data.session;
  document.getElementById("msg").textContent="Login successful. Ab Authorize Claude dabao.";
}

async function approve(){
  if(!session){
    document.getElementById("msg").textContent="Pehle login karo.";
    return;
  }

  const params=new URLSearchParams(location.search);

  const body={
    client_id:params.get("client_id"),
    redirect_uri:params.get("redirect_uri"),
    state:params.get("state"),
    code_challenge:params.get("code_challenge"),
    code_challenge_method:params.get("code_challenge_method"),
    response_type:params.get("response_type"),
    supabase_token:session.access_token
  };

  const r=await fetch("/oauth/approve",{
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body)
  });

  const data=await r.json();

  if(!r.ok){
    document.getElementById("msg").textContent=data.error;
    return;
  }

  location.href=data.redirect;
}
</script>
</body>
</html>`;

function oauthError(res, status, error, description) {
  return res.status(status).json({
    error,
    error_description: description
  });
}

// OAuth protected resource discovery
app.get("/.well-known/oauth-protected-resource", (req,res)=>{
  res.json({
    resource: BASE_URL + "/mcp",
    authorization_servers: [BASE_URL],
    bearer_methods_supported: ["header"],
    scopes_supported: ["mcp"]
  });
});

// OAuth authorization server discovery
app.get("/.well-known/oauth-authorization-server", (req,res)=>{
  res.json({
    issuer: BASE_URL,
    authorization_endpoint: BASE_URL + "/authorize",
    token_endpoint: BASE_URL + "/oauth/token",
    registration_endpoint: BASE_URL + "/oauth/register",
    response_types_supported: ["code"],
    grant_types_supported: ["authorization_code","refresh_token"],
    code_challenge_methods_supported: ["S256"],
    token_endpoint_auth_methods_supported: ["none"],
    scopes_supported: ["mcp","offline_access"]
  });
});

// Claude DCR client registration
app.post("/oauth/register", (req,res)=>{
  const name = req.body.client_name || "MCP Client";
  const redirects = req.body.redirect_uris;

  if(!Array.isArray(redirects) || redirects.length === 0){
    return oauthError(res,400,"invalid_client_metadata","redirect_uris required");
  }

  const clientId = crypto.randomUUID();

  oauthClients.set(clientId,{
    client_id:clientId,
    client_name:name,
    redirect_uris:redirects,
    token_endpoint_auth_method:"none"
  });

  res.status(201).json({
    client_id:clientId,
    client_name:name,
    redirect_uris:redirects,
    token_endpoint_auth_method:"none"
  });
});

// Authorization login page
app.get("/authorize",(req,res)=>{
  const {
    client_id,
    redirect_uri,
    response_type,
    code_challenge,
    code_challenge_method
  }=req.query;

  const client=oauthClients.get(client_id);

  if(!client || !client.redirect_uris.includes(redirect_uri)){
    return res.status(400).send("Unknown OAuth client or redirect URI.");
  }

  if(response_type!=="code" ||
     !code_challenge ||
     code_challenge_method!=="S256"){
    return res.status(400).send("OAuth PKCE S256 required.");
  }

  res.type("html").send(OAUTH_PAGE);
});

// Login complete, authorize Claude
app.post("/oauth/approve",async(req,res)=>{
  const p=req.body;
  const client=oauthClients.get(p.client_id);

  if(!client || !client.redirect_uris.includes(p.redirect_uri)){
    return oauthError(res,400,"invalid_client","Unknown client.");
  }

  if(!p.code_challenge || p.code_challenge_method!=="S256"){
    return oauthError(res,400,"invalid_request","PKCE S256 required.");
  }

  try{
    const check=await fetch(
      process.env.SUPABASE_URL + "/auth/v1/user",
      {
        headers:{
          "apikey":process.env.SUPABASE_ANON_KEY,
          "Authorization":"Bearer "+p.supabase_token
        }
      }
    );

    if(!check.ok){
      return oauthError(res,401,"login_required","Please login again.");
    }

    const user=await check.json();
    const code=crypto.randomBytes(32).toString("hex");

    oauthCodes.set(code,{
      client_id:p.client_id,
      redirect_uri:p.redirect_uri,
      code_challenge:p.code_challenge,
      user_id:user.id,
      expires:Date.now()+5*60*1000
    });

    const callback=new URL(p.redirect_uri);
    callback.searchParams.set("code",code);

    if(p.state) callback.searchParams.set("state",p.state);

    res.json({redirect:callback.toString()});

  }catch(error){
    console.error(error);
    oauthError(res,500,"server_error","Authorization failed.");
  }
});

// Exchange authorization code for access token
app.post("/oauth/token",async(req,res)=>{
  const {
    grant_type,
    code,
    redirect_uri,
    client_id,
    code_verifier
  }=req.body;

  if(grant_type!=="authorization_code"){
    return oauthError(res,400,"unsupported_grant_type","Use authorization_code.");
  }

  const record=oauthCodes.get(code);

  if(!record || record.expires<Date.now()){
    oauthCodes.delete(code);
    return oauthError(res,400,"invalid_grant","Code expired.");
  }

  if(record.client_id!==client_id ||
     record.redirect_uri!==redirect_uri){
    return oauthError(res,400,"invalid_grant","Client mismatch.");
  }

  const challenge=crypto
    .createHash("sha256")
    .update(code_verifier || "")
    .digest("base64url");

  if(challenge!==record.code_challenge){
    return oauthError(res,400,"invalid_grant","PKCE verification failed.");
  }

  oauthCodes.delete(code);

  const accessToken=crypto.randomBytes(32).toString("hex");

  oauthTokens.set(accessToken,{
    user_id:record.user_id,
    client_id,
    expires:Date.now()+60*60*1000
  });

  res.json({
    access_token:accessToken,
    token_type:"Bearer",
    expires_in:3600,
    scope:"mcp"
  });
});

// MCP OAuth token validation
function requireOAuthAccessToken(req,res,next){
  const auth=req.get("authorization") || "";
  const token=auth.startsWith("Bearer ") ? auth.slice(7) : "";
  const record=oauthTokens.get(token);

  if(!record || record.expires<Date.now()){
    return res.status(401)
      .set("WWW-Authenticate",
        'Bearer resource_metadata="' +
        BASE_URL +
        '/.well-known/oauth-protected-resource"')
      .json({error:"OAuth login required."});
  }

  next();
}