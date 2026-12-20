import os,sys,time,json,contextlib,subprocess,joblib,numpy as np,pandas as pd,streamlit as st,plotly.express as px,plotly.graph_objects as go
import pipeline as P
import auth
st.set_page_config('AssetIQ - AI Asset Management',page_icon='◈',layout='wide')

def _open_dashboard():
    st.session_state['show_dashboard']=True
    st.query_params['view']='dashboard'

def _go_home():
    st.session_state['show_dashboard']=False
    st.query_params.clear()

def _load_xgb_bundle(path):
    try:
        return joblib.load(path)
    except Exception as _e:
        if 'input stream corrupted' not in str(_e).lower():
            raise
    import joblib.numpy_pickle as _jnp, xgboost as _xgb
    class _StubBooster:
        def __setstate__(self, state):
            self._raw_state = state
    with open(path, 'rb') as _f:
        _u = _jnp.NumpyUnpickler(path, _f, ensure_native_byte_order='auto')
        _orig = _u.find_class
        _u.find_class = lambda mod, name: _StubBooster if (mod == 'xgboost.core' and name == 'Booster') else _orig(mod, name)
        _obj = _u.load()
    _buf = bytes(_obj['model']._Booster._raw_state['handle'])
    _idx = _buf.find(b'\x05Model{')
    if _idx == -1:
        raise ValueError(f'Unable to locate XGBoost model payload in {path}')
    _b = _xgb.Booster()
    _b.load_model(bytearray(_buf[_idx + 6:-1]))
    _obj['model']._Booster = _b
    return _obj

def _queue(flag):
    st.session_state[flag]=True

def _submit_login():
    st.session_state['_pending_login']=(st.session_state.get('login_u',''),st.session_state.get('login_p',''))
    st.session_state['_busy_login']=True

def _genai_log_len():
    try:
        p='logs/genai_log.csv'
        if os.path.exists(p): return len(pd.read_csv(p))
    except Exception:
        pass
    return 0

def _read_llm_source(kind,prev_rows):
    try:
        p='logs/genai_log.csv'
        if os.path.exists(p):
            df=pd.read_csv(p)
            if len(df)>prev_rows:
                sub=df.iloc[prev_rows:]
                m=sub[sub['kind']==kind]
                return str((m if len(m) else sub).iloc[-1]['source'])
    except Exception:
        pass
    return 'template'

def _show_gen_status(source,label):
    src=str(source or 'template')
    if src=='openai':
        st.success(f'{label} generated successfully with OpenAI.')
    elif src=='gemini':
        st.success(f'{label} generated successfully with Gemini.')
    elif src.startswith('gemini ('):
        st.success(f'{label} generated with Gemini ({src[8:-1]}).')
    elif src.startswith('template (LLM failed'):
        st.warning(f'AI generation unavailable — displaying template-based fallback ({src}).')
    else:
        st.info('Template-based fallback displayed (no AI API key configured).')

def _render_gen_result(res_key,label,filter_asset=None):
    res=st.session_state.get(res_key)
    if not res: return
    if filter_asset is not None and res.get('asset_id')!=filter_asset: return
    if res.get('error'):
        st.error(res['error']); return
    _show_gen_status(res.get('source','template'),label)
    with st.container(border=True):
        st.markdown(res['text'])

def _sign_out():
    u=st.session_state.get('auth_user')
    if u:
        P.audit('logout',u['username'],u['role'])
    st.session_state.pop('auth_user',None)
    st.session_state.pop('aiq_active_tab',None)
    st.session_state['aiq_login_flash']=('info','Signed out successfully.')
    st.session_state['show_dashboard']=True
    st.query_params['view']='dashboard'

if st.query_params.get('view')=='dashboard':
    st.session_state['show_dashboard']=True

if not st.session_state.get('show_dashboard',False):
    import streamlit.components.v1 as components
    _landing_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),'landing.html')
    with open(_landing_path,'r',encoding='utf-8') as _f:
        _landing_html=_f.read()
    _bridge_js="""<script>(function(){
function enterDashboard(e){
  if(e){e.preventDefault();e.stopPropagation();}
  try{
    var btns=window.parent.document.querySelectorAll('button');
    for(var i=0;i<btns.length;i++){
      if((btns[i].innerText||btns[i].textContent||'').trim()==='Enter AssetIQ'){
        btns[i].click();return;
      }
    }
  }catch(err){}
  try{
    var u=new URL(window.parent.location.href);
    u.searchParams.set('view','dashboard');
    window.parent.location.href=u.toString();
  }catch(err){
    try{window.parent.location.search='?view=dashboard';}catch(e2){}
  }
}
var links=document.querySelectorAll('a.btn');
for(var i=0;i<links.length;i++){
  var label=(links[i].textContent||'').trim().toLowerCase();
  if(label==='get started'||label==='explore the system'){
    links[i].setAttribute('role','button');
    links[i].style.cursor='pointer';
    links[i].addEventListener('click',enterDashboard);
  }
}
})();</script>"""
    _landing_html=_landing_html.replace('</body>',_bridge_js+'</body>',1) if '</body>' in _landing_html else _landing_html+_bridge_js
    st.markdown("""<style>
html,body,.stApp,[data-testid=stAppViewContainer],[data-testid=stMain]{background:#000!important;overflow:hidden!important}
[data-testid=stHeader],[data-testid=stToolbar],[data-testid=stSidebar],[data-testid=collapsedControl],[data-testid=stSidebarCollapsedControl],[data-testid=stStatusWidget],footer,#MainMenu{display:none!important}
.block-container,[data-testid=stMainBlockContainer]{padding:0!important;margin:0!important;max-width:100vw!important}
iframe{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important;border:0!important;margin:0!important;z-index:9999!important;background:#000!important}
[data-testid=stButton]{position:fixed!important;left:-9999px!important;top:0!important;width:1px!important;height:1px!important;opacity:0!important;overflow:hidden!important;pointer-events:none!important}
</style>""",unsafe_allow_html=True)
    components.html(_landing_html,height=900,scrolling=True)
    st.button('Enter AssetIQ',key='enter_assetiq_dashboard',on_click=_open_dashboard)
    st.stop()

if not st.session_state.get('auth_user'):
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Josefin+Sans:wght@300;400;600;700&family=Inter:wght@400;500;600;700&display=swap');
html,body,.stApp{background:#000!important;color:#fff!important;font-family:"Inter",system-ui,sans-serif}
.stApp{background:radial-gradient(ellipse 55% 45% at 15% 15%,rgba(178,75,255,.20),transparent 60%),radial-gradient(ellipse 50% 42% at 85% 20%,rgba(0,200,255,.18),transparent 60%),radial-gradient(ellipse 50% 45% at 50% 95%,rgba(58,107,255,.14),transparent 60%),#000!important}
[data-testid=stHeader],[data-testid=stToolbar],[data-testid=stSidebar],[data-testid=collapsedControl],[data-testid=stSidebarCollapsedControl],[data-testid=stStatusWidget],footer,#MainMenu{display:none!important}
.block-container,[data-testid=stMainBlockContainer]{padding:2rem 1rem!important;max-width:100vw!important}
.st-key-aiq_login_card{max-width:440px!important;margin:clamp(3vh,8vh,10vh) auto 0!important;padding:34px 30px 26px!important;background:linear-gradient(160deg,rgba(255,255,255,.085),rgba(255,255,255,.032))!important;backdrop-filter:blur(22px) saturate(150%)!important;-webkit-backdrop-filter:blur(22px) saturate(150%)!important;border:1px solid rgba(255,255,255,.16)!important;border-top:2px solid rgba(0,200,255,.72)!important;border-radius:24px!important;box-shadow:0 24px 64px rgba(0,0,0,.68),0 0 42px rgba(0,200,255,.09),inset 0 1px 0 rgba(255,255,255,.22)!important}
.st-key-aiq_login_card [data-testid=stForm]{background:transparent!important;border:0!important;box-shadow:none!important;padding:0!important}
.aiq-login-logo{font-family:"Josefin Sans",sans-serif;font-size:2.35rem;font-weight:700;text-align:center;background:linear-gradient(90deg,#b24bff,#e070ff 55%,#00c8ff);-webkit-background-clip:text;background-clip:text;color:transparent;letter-spacing:.5px;line-height:1.1}
.aiq-login-pill{display:table;margin:8px auto 12px;padding:3px 12px;border-radius:999px;font-size:.68rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:#00c8ff;background:rgba(0,200,255,.12);border:1px solid rgba(0,200,255,.32)}
.aiq-login-sub{text-align:center;color:#b9bdd6;font-size:.9rem;margin-bottom:20px}
.aiq-login-foot{text-align:center;color:#8e95b8;font-size:.76rem;line-height:1.45;margin-top:14px}
[data-testid=stTextInput] label p{color:#d9ddf2!important;font-size:.82rem!important;font-weight:500!important}
[data-testid=stTextInput] input{background:#0d101c!important;border:1px solid rgba(255,255,255,.22)!important;border-radius:12px!important;color:#fff!important;-webkit-text-fill-color:#fff!important;padding:.6rem .85rem!important}
[data-testid=stTextInput] input:focus{border-color:#00c8ff!important;box-shadow:0 0 0 1px rgba(0,200,255,.35)!important}
[data-testid=stFormSubmitButton]>button{width:100%!important;background:linear-gradient(135deg,#00c8ff,#b24bff)!important;color:#001018!important;border:0!important;border-radius:999px!important;padding:.62rem 1.2rem!important;font-weight:700!important;box-shadow:0 0 22px rgba(0,200,255,.35)!important;margin-top:6px!important}
[data-testid=stFormSubmitButton]>button *{color:#001018!important}
.st-key-aiq_login_back button{width:100%!important;background:rgba(255,255,255,.06)!important;color:#d9ddf2!important;border:1px solid rgba(255,255,255,.18)!important;border-radius:999px!important;padding:.48rem 1rem!important;font-weight:500!important;box-shadow:none!important}
.st-key-aiq_login_back button:hover{border-color:#00c8ff!important;color:#00c8ff!important}
[data-testid=stAlert]{background:rgba(255,255,255,.06)!important;border:1px solid rgba(255,255,255,.16)!important;border-radius:12px!important;color:#fff!important}
</style>""",unsafe_allow_html=True)
    _login_slot=st.empty()
    with _login_slot.container(key='aiq_login_card'):
        st.markdown("<div class='aiq-login-logo'>AssetIQ</div><div class='aiq-login-pill'>Secure Access</div><div class='aiq-login-sub'>Sign in to your Asset Management Console</div>",unsafe_allow_html=True)
        if auth.configured_users_count()==0:
            st.warning('No accounts configured yet. Set role credentials via environment variables (see `.env.example`) or Streamlit Secrets, then reload.')
        else:
            _lflash=st.session_state.pop('aiq_login_flash',None)
            if _lflash:
                (_lvl,_lmsg)=_lflash
                if _lvl=='error': st.error(_lmsg)
                elif _lvl=='warning': st.warning(_lmsg)
                else: st.info(_lmsg)
            _busy_login=st.session_state.get('_busy_login',False)
            _lock_until=st.session_state.get('aiq_lock_until',0.0)
            _now=time.time()
            with st.form('aiq_login_form',clear_on_submit=False):
                _uname=st.text_input('Username',placeholder='Enter username',autocomplete='username',key='login_u')
                _pwd=st.text_input('Password',type='password',placeholder='Enter password',autocomplete='current-password',key='login_p')
                _submit=st.form_submit_button('Sign In',icon=':material/login:',disabled=_busy_login,on_click=_submit_login)
            if _busy_login:
                _sub_u,_sub_p=st.session_state.pop('_pending_login',('',''))
                _login_ok=False
                with st.spinner('Signing in...'):
                    try:
                        if time.time()<_lock_until:
                            st.session_state['aiq_login_flash']=('error',f'Too many failed attempts. Try again in {int(_lock_until-time.time())+1}s.')
                        else:
                            _user=auth.authenticate(_sub_u,_sub_p)
                            if _user:
                                st.session_state['auth_user']=_user
                                st.session_state['aiq_login_fails']=0
                                st.session_state['aiq_lock_until']=0.0
                                st.session_state['aiq_dash_flash']=('success','Signed in successfully')
                                st.session_state.pop('login_p',None)
                                P.audit('login_success',_user['username'],_user['role'])
                                _login_ok=True
                            else:
                                _fails=st.session_state.get('aiq_login_fails',0)+1
                                st.session_state['aiq_login_fails']=_fails
                                P.audit('login_failed',(_sub_u or '').strip().lower()[:40],f'attempt={_fails}')
                                if _fails>=5:
                                    st.session_state['aiq_lock_until']=time.time()+30
                                    st.session_state['aiq_login_fails']=0
                                    st.session_state['aiq_login_flash']=('error','Too many failed attempts. Login paused for 30 seconds.')
                                else:
                                    st.session_state['aiq_login_flash']=('error','Invalid username or password')
                    except Exception as _e:
                        st.session_state['aiq_login_flash']=('error',f'Sign in failed: {_e}')
                    finally:
                        st.session_state['_busy_login']=False
                if _login_ok:
                    _login_slot.empty()
                st.rerun()
        with st.container(key='aiq_login_back'):
            st.button('Back to Home',icon=':material/arrow_back:',key='login_back_home',on_click=_go_home)
        st.markdown("<div class='aiq-login-foot'>Role-based access enforced<br>Operator · Maintenance Engineer · Plant Manager · CFO · Admin</div>",unsafe_allow_html=True)
    st.stop()

_auth_user=st.session_state['auth_user']
_auth_role=_auth_user['role']

import plotly.io as pio
px.defaults.template='plotly_dark'
px.defaults.color_discrete_sequence=['#00c8ff','#b24bff','#ff7ab6','#3a6bff','#22d3ee','#c084fc']
_pd=pio.templates['plotly_dark'].layout
_pd.paper_bgcolor='rgba(0,0,0,0)'; _pd.plot_bgcolor='rgba(0,0,0,0)'
_pd.margin=dict(l=16,r=16,t=52,b=16)
_pd.font=dict(family='Inter, Josefin Sans, system-ui, sans-serif',color='#d9ddf2',size=12)
_pd.title=dict(font=dict(family='Josefin Sans, Inter, sans-serif',color='#ffffff',size=16),x=0.01)
_pd.xaxis=dict(gridcolor='rgba(255,255,255,0.08)',zerolinecolor='rgba(255,255,255,0.12)',color='#b9bdd6')
_pd.yaxis=dict(gridcolor='rgba(255,255,255,0.08)',zerolinecolor='rgba(255,255,255,0.12)',color='#b9bdd6')
_pd.legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(color='#d9ddf2'))
_pd.hoverlabel=dict(bgcolor='#0d101c',bordercolor='#00c8ff',font=dict(color='#ffffff'))

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Josefin+Sans:wght@300;400;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root{--bg:#000;--t:#fff;--m:#b9bdd6;--cy:#00c8ff;--pu:#b24bff;--pk:#ff7ab6;--glass:rgba(255,255,255,.055);--gb:rgba(255,255,255,.15)}
html,body,.stApp{background:#000!important;color:#fff!important;font-family:"Inter",system-ui,sans-serif}
.stApp{background:radial-gradient(ellipse 60% 45% at 10% 8%,rgba(178,75,255,.14),transparent 60%),radial-gradient(ellipse 55% 40% at 92% 14%,rgba(0,200,255,.12),transparent 60%),radial-gradient(ellipse 50% 45% at 50% 98%,rgba(58,107,255,.10),transparent 60%),#000!important}
[data-testid=stHeader]{background:rgba(0,0,0,.72)!important;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-bottom:1px solid rgba(255,255,255,.07)}
[data-testid=stHeader] *{color:#e8ebff}
[data-testid=stToolbar] [data-testid=stActionButtonIcon],[data-testid=stStatusWidget]{color:#b9bdd6}
#MainMenu,footer{visibility:hidden}
.block-container,[data-testid=stMainBlockContainer]{padding-top:3.8rem!important;padding-bottom:2.4rem!important;max-width:1400px!important}

/* Sidebar */
[data-testid=stSidebar]{background:rgba(8,10,20,.92)!important;backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);border-right:1px solid rgba(255,255,255,.12)}
[data-testid=stSidebar] label,[data-testid=stSidebar] p,[data-testid=stSidebar] span,[data-testid=stSidebar] h1,[data-testid=stSidebar] h2,[data-testid=stSidebar] h3{color:#e8ebff}
[data-testid=stSidebar] [data-testid=stCaptionContainer] p{color:#9ca3c4!important}

/* Branding & typography */
h1,h2,h3{font-family:"Josefin Sans","Inter",sans-serif!important;color:#fff!important;letter-spacing:-.01em}
.aiq-logo{font-family:"Josefin Sans",sans-serif;font-size:clamp(1.6rem,2.6vw,2.05rem);font-weight:700;background:linear-gradient(90deg,#b24bff,#e070ff 55%,#00c8ff);-webkit-background-clip:text;background-clip:text;color:transparent;letter-spacing:.4px;line-height:1.1}
.aiq-badge{display:inline-block;margin-left:10px;padding:3px 10px;border-radius:999px;font-size:.68rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#00c8ff;background:rgba(0,200,255,.12);border:1px solid rgba(0,200,255,.32);vertical-align:middle}
.aiq-brand{display:flex;align-items:center;flex-wrap:wrap;gap:4px}
.aiq-sub{color:#b9bdd6;font-size:.82rem;margin-top:2px}
.aiq-side-logo{font-family:"Josefin Sans",sans-serif;font-size:1.75rem;font-weight:700;background:linear-gradient(90deg,#b24bff,#e070ff);-webkit-background-clip:text;background-clip:text;color:transparent;line-height:1.1;margin-bottom:2px}

/* Sticky compact pill nav with icons */
.st-key-aiq_nav{position:sticky!important;top:3.2rem!important;z-index:80!important;background:rgba(8,11,22,.82)!important;backdrop-filter:blur(20px) saturate(150%)!important;-webkit-backdrop-filter:blur(20px) saturate(150%)!important;border:1px solid rgba(255,255,255,.15)!important;border-radius:18px!important;padding:6px 10px!important;margin:6px 0 18px!important;box-shadow:0 12px 32px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.16)!important}
.st-key-aiq_nav [data-testid=stButtonGroup]{display:flex!important;flex-wrap:nowrap!important;overflow-x:auto!important;gap:6px!important;scrollbar-width:none;-webkit-overflow-scrolling:touch;padding:2px 0!important}
.st-key-aiq_nav [data-testid=stButtonGroup]::-webkit-scrollbar{display:none}
.st-key-aiq_nav [data-testid=stButtonGroup]>div{flex-wrap:nowrap!important;gap:6px!important}
.st-key-aiq_nav button{white-space:nowrap!important;flex:0 0 auto!important;border-radius:999px!important;padding:.38rem .85rem!important;font-size:.82rem!important;font-weight:500!important;border:1px solid rgba(255,255,255,.12)!important;background:rgba(255,255,255,.04)!important;color:#d9ddf2!important;min-height:2.1rem!important;transition:all .18s ease!important}
.st-key-aiq_nav button:hover{border-color:rgba(0,200,255,.55)!important;color:#fff!important;background:rgba(0,200,255,.12)!important}
.st-key-aiq_nav button[kind=pillsActive],.st-key-aiq_nav button[aria-pressed=true],.st-key-aiq_nav button[aria-checked=true]{background:linear-gradient(135deg,#00c8ff,#6f6bff)!important;border-color:rgba(0,200,255,.8)!important;color:#001018!important;font-weight:700!important;box-shadow:0 0 18px rgba(0,200,255,.42)!important}
.st-key-aiq_nav button[kind=pillsActive] *,.st-key-aiq_nav button[aria-pressed=true] *,.st-key-aiq_nav button[aria-checked=true] *{color:#001018!important}

/* Header alignment */
.st-key-aiq_header [data-testid=stHorizontalBlock]{align-items:center!important;gap:12px!important}
.st-key-aiq_home_top,.st-key-aiq_home_side{display:flex;justify-content:flex-end}
.st-key-aiq_home_top button,.st-key-aiq_home_side button{background:rgba(255,255,255,.07)!important;color:#fff!important;border:1px solid rgba(255,255,255,.22)!important;border-radius:999px!important;padding:.45rem 1.05rem!important;font-weight:600!important;font-size:.82rem!important;white-space:nowrap!important;backdrop-filter:blur(12px)!important;box-shadow:none!important}
.st-key-aiq_home_top button:hover,.st-key-aiq_home_side button:hover{border-color:#00c8ff!important;color:#00c8ff!important;background:rgba(0,200,255,.10)!important}
.st-key-aiq_home_side{justify-content:stretch}
.st-key-aiq_home_side button{width:100%!important}

/* Frosted-glass KPI cards (no truncation) */
[data-testid=stMetric]{background:linear-gradient(160deg,rgba(255,255,255,.08),rgba(255,255,255,.035))!important;backdrop-filter:blur(18px) saturate(140%)!important;-webkit-backdrop-filter:blur(18px) saturate(140%)!important;border:1px solid rgba(255,255,255,.15)!important;border-top:2px solid rgba(0,200,255,.65)!important;border-radius:18px!important;padding:15px 17px!important;min-height:100px!important;box-shadow:0 10px 30px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.18)!important;overflow:visible!important;transition:border-color .18s ease,box-shadow .18s ease!important}
[data-testid=stMetric]:hover{border-color:rgba(178,75,255,.55)!important;border-top-color:#00c8ff!important;box-shadow:0 12px 32px rgba(0,200,255,.14),inset 0 1px 0 rgba(255,255,255,.24)!important}
[data-testid=stMetric] > div{min-width:0!important;overflow:visible!important}
[data-testid=stMetricLabel],[data-testid=stMetricLabel] *{color:#b9bdd6!important;font-size:.82rem!important;font-weight:500!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important;line-height:1.25!important}
[data-testid=stMetricValue],[data-testid=stMetricValue] *{color:#fff!important;font-weight:700!important;font-size:clamp(1.3rem,2.1vw,1.85rem)!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important;overflow-wrap:anywhere!important;line-height:1.18!important}
[data-testid=stMetricDelta] *{font-size:.78rem!important}

/* Frosted-glass chart panels, dataframes, forms, health card */
.stPlotlyChart,[data-testid=stDataFrame],[data-testid=stForm],[data-testid=stJson],.st-key-aiq_health{background:rgba(255,255,255,.048)!important;backdrop-filter:blur(18px) saturate(135%)!important;-webkit-backdrop-filter:blur(18px) saturate(135%)!important;border:1px solid rgba(255,255,255,.14)!important;border-radius:20px!important;padding:12px!important;box-shadow:0 12px 36px rgba(0,0,0,.48),inset 0 1px 0 rgba(255,255,255,.14)!important}
.st-key-aiq_health{padding:20px 22px!important;height:100%!important}
.st-key-aiq_health p{color:#e8ebff}
.st-key-aiq_health [data-testid=stCaptionContainer] p{color:#b9bdd6!important;margin-top:8px}
[data-testid=stDataFrame]{overflow:auto!important}
[data-testid=stMarkdownContainer] p,[data-testid=stMarkdownContainer] li{color:#e8ebff}
[data-testid=stCaptionContainer] p{color:#b9bdd6!important}

/* Dropdowns, popovers, inputs, multiselects — crisp visible text */
[data-baseweb=select]>div{background:#0d101c!important;border:1px solid rgba(255,255,255,.22)!important;border-radius:12px!important;color:#fff!important}
[data-baseweb=select]>div:hover,[data-baseweb=select]>div:focus-within{border-color:#00c8ff!important;box-shadow:0 0 0 1px rgba(0,200,255,.35)!important}
[data-baseweb=select] span,[data-baseweb=select] div,[data-baseweb=select] input{color:#fff!important;-webkit-text-fill-color:#fff!important}
[data-baseweb=select] svg{fill:#00c8ff!important;color:#00c8ff!important}
[data-baseweb=popover],[data-baseweb=popover]>div,ul[role=listbox],[data-baseweb=menu]{background:#0d101c!important;border:1px solid rgba(0,200,255,.32)!important;border-radius:12px!important;color:#f4f6ff!important;box-shadow:0 16px 40px rgba(0,0,0,.75)!important}
[role=option],[data-baseweb=menu] li{background:transparent!important;color:#f4f6ff!important}
[role=option] *,[data-baseweb=menu] li *{color:#f4f6ff!important}
[role=option]:hover,[role=option][aria-selected=true],[data-baseweb=menu] li:hover{background:rgba(0,200,255,.20)!important;color:#fff!important}
[data-baseweb=tag]{background:rgba(178,75,255,.26)!important;border:1px solid rgba(178,75,255,.55)!important;border-radius:8px!important;color:#fff!important}
[data-baseweb=tag] *{color:#fff!important}
[data-testid=stTextInput] input,[data-testid=stTextArea] textarea{background:#0d101c!important;border:1px solid rgba(255,255,255,.22)!important;border-radius:12px!important;color:#fff!important;-webkit-text-fill-color:#fff!important}
[data-testid=stTextInput] input:focus,[data-testid=stTextArea] textarea:focus{border-color:#00c8ff!important}

/* Buttons & progress bars */
.stButton>button,.stDownloadButton>button,[data-testid=stFormSubmitButton]>button{background:linear-gradient(135deg,#00c8ff,#b24bff)!important;color:#001018!important;border:0!important;border-radius:999px!important;padding:.5rem 1.2rem!important;font-weight:700!important;box-shadow:0 0 18px rgba(0,200,255,.28)!important;transition:opacity .15s ease,transform .15s ease!important}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid=stFormSubmitButton]>button:hover{opacity:.92!important;transform:translateY(-1px)}
.stButton>button *,.stDownloadButton>button *,[data-testid=stFormSubmitButton]>button *{color:#001018!important}
.stProgress>div>div>div{background:rgba(255,255,255,.10)!important;border-radius:999px!important}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#00c8ff,#b24bff)!important;border-radius:999px!important}

/* Alerts & sliders */
[data-testid=stAlert]{background:rgba(255,255,255,.06)!important;border:1px solid rgba(255,255,255,.16)!important;border-radius:14px!important;color:#fff!important}

/* Responsive layout */
@media(max-width:900px){
  .block-container,[data-testid=stMainBlockContainer]{padding:3.4rem .75rem 2rem!important}
  .st-key-aiq_nav{top:2.9rem!important;border-radius:14px!important;padding:5px 7px!important}
  [data-testid=stHorizontalBlock]{flex-wrap:wrap!important;gap:.65rem!important}
  [data-testid=stColumn]{min-width:46%!important;flex:1 1 46%!important}
  .st-key-aiq_header [data-testid=stHorizontalBlock]{flex-wrap:nowrap!important}
  .st-key-aiq_header [data-testid=stColumn]{min-width:0!important;flex:1 1 auto!important}
  .st-key-aiq_header [data-testid=stColumn]:last-child{flex:0 0 auto!important}
  .aiq-badge{display:none}
  [data-testid=stMetric]{padding:12px 13px!important;min-height:88px!important}
}
@media(max-width:520px){
  .st-key-aiq_nav button{padding:.34rem .7rem!important;font-size:.78rem!important}
  .st-key-aiq_home_top button{padding:.38rem .75rem!important;font-size:.76rem!important}
}
</style>""",unsafe_allow_html=True)
with st.container(key='aiq_header'):
    _hl,_hr=st.columns([5,1.3],vertical_alignment='center')
    _hl.markdown("<div class='aiq-brand'><span class='aiq-logo'>AssetIQ</span><span class='aiq-badge'>AI Asset Management</span></div><div class='aiq-sub'>Predict. Prevent. Prioritize.</div>",unsafe_allow_html=True)
    with _hr:
        with st.container(key='aiq_home_top'):
            st.button('Back to Home',icon=':material/home:',key='back_home_top',on_click=_go_home)
_dflash=st.session_state.pop('aiq_dash_flash',None)
if _dflash:
    _lvl,_msg=_dflash
    if _lvl=='success': st.success(_msg)
    elif _lvl=='error': st.error(_msg)
    else: st.info(_msg)
if not os.path.exists('models/failure_classifier.pkl') or not os.path.exists('output/predictions_latest.csv'):
    st.error('Data/models missing.')
    _busy_init=st.session_state.get('_busy_init',False)
    st.button('Generate data + train models (~2 min)',key='btn_init_models',disabled=_busy_init,on_click=_queue,args=('_busy_init',))
    if _busy_init:
        with st.spinner('Generating data and training models...'):
            try:
                subprocess.run([sys.executable,'generate_data.py'],check=True); P.run(lambda *a:None)
                st.session_state['aiq_dash_flash']=('success','Data generated and models trained successfully.')
            except Exception as _e:
                st.session_state['aiq_dash_flash']=('error',f'Failed to generate data or train models: {_e}')
            finally:
                st.session_state['_busy_init']=False
        st.rerun()
    st.stop()
@st.cache_data(show_spinner=False)
def ld(p,dates=()): return pd.read_csv(p,parse_dates=list(dates))
@st.cache_data(show_spinner=False)
def sensors(): return P.clean(ld('data/sensor_data.csv',['timestamp']))
A=ld('data/assets.csv',['install_date']); pr=ld('output/predictions_latest.csv'); rel=ld('output/reliability_metrics.csv'); cr=ld('output/criticality.csv'); tco=ld('output/tco_analysis.csv'); Hm=ld('output/hierarchy_metrics.csv')
fail=ld('data/failure_events.csv',['failure_date']); mh=ld('data/maintenance_history.csv',['opened_date','closed_date']); sens=sensors(); met=json.load(open('output/metrics.json'))
Mx=A.merge(pr[['asset_id','failure_prob','rul_days','source']],on='asset_id',how='left').merge(rel[['asset_id','mtbf','mttr','availability','failures','bad_actor','preventive_ratio']],on='asset_id').merge(cr[['asset_id','impact_score','risk','segment']],on='asset_id')
ALL=['Dashboard','Assets','Asset Detail','Maintenance','Sensor Monitoring','Failure Prediction','RUL','Work Orders','Spare Parts','TCO','Reports','Admin']
ROLES={'Operator':['Dashboard','Assets','Asset Detail','Sensor Monitoring','Work Orders'],
 'Maintenance Engineer':['Dashboard','Assets','Asset Detail','Maintenance','Sensor Monitoring','Failure Prediction','RUL','Work Orders','Spare Parts'],
 'Plant Manager':ALL[:-1],'CFO':['Dashboard','Assets','Spare Parts','TCO','Reports'],'Admin':ALL}
ICONS={'Dashboard':':material/dashboard:','Assets':':material/inventory_2:','Asset Detail':':material/precision_manufacturing:',
 'Maintenance':':material/build:','Sensor Monitoring':':material/sensors:','Failure Prediction':':material/warning:',
 'RUL':':material/hourglass_bottom:','Work Orders':':material/assignment:','Spare Parts':':material/category:',
 'TCO':':material/payments:','Reports':':material/description:','Admin':':material/admin_panel_settings:'}
st.sidebar.markdown("<div class='aiq-side-logo'>AssetIQ</div>",unsafe_allow_html=True)
st.sidebar.caption('Enterprise Asset Console')
st.sidebar.markdown(f"<div style='background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.14);border-radius:12px;padding:10px 12px;margin:6px 0 12px'><div style='font-size:.72rem;color:#9ca3c4;text-transform:uppercase;letter-spacing:.06em'>Signed in</div><div style='font-weight:700;color:#fff;margin-top:2px'>{_auth_user['username']}</div><div style='display:inline-block;margin-top:6px;padding:2px 9px;border-radius:999px;font-size:.72rem;font-weight:600;color:#00c8ff;background:rgba(0,200,255,.12);border:1px solid rgba(0,200,255,.32)'>{_auth_role}</div></div>",unsafe_allow_html=True)
if _auth_role=='Admin':
    role=st.sidebar.selectbox('View as role',list(ROLES),index=list(ROLES).index('Admin'))
else:
    role=_auth_role
sc=Mx
if role=='Operator':
    _ops=sorted(A.operator.unique())
    if _auth_role=='Operator' and _auth_user.get('scope_id') in _ops:
        uid=_auth_user['scope_id']
        st.sidebar.caption(f'Assigned Operator ID: {uid}')
    else:
        uid=st.sidebar.selectbox('Operator ID',_ops)
    sc=Mx[Mx.operator==uid]
if role=='Maintenance Engineer':
    _engs=sorted(A.engineer.unique())
    if _auth_role=='Maintenance Engineer' and _auth_user.get('scope_id') in _engs:
        uid=_auth_user['scope_id']
        st.sidebar.caption(f'Assigned Engineer ID: {uid}')
    else:
        uid=st.sidebar.selectbox('Engineer ID',_engs)
    sc=Mx[Mx.engineer==uid]
st.sidebar.caption(f'{len(sc)} assets in scope'); ids=set(sc.asset_id)
with st.sidebar:
    st.markdown('---')
    if st.session_state.pop('_cp_clear',False):
        for _k in ('cp_cur','cp_new','cp_cfm'): st.session_state.pop(_k,None)
    with st.expander('Change Password',icon=':material/lock_reset:',expanded=st.session_state.get('_cp_expand',False)):
        _cp_flash=st.session_state.pop('aiq_cp_flash',None)
        if _cp_flash:
            _cl,_cm=_cp_flash
            if _cl=='success': st.success(str(_cm))
            else: st.error(str(_cm))
        _busy_cp=st.session_state.get('_busy_cp',False)
        with st.form('aiq_chg_pwd_form',clear_on_submit=False):
            _cur=st.text_input('Current password',type='password',key='cp_cur',disabled=_busy_cp)
            _new=st.text_input('New password',type='password',key='cp_new',disabled=_busy_cp)
            _cfm=st.text_input('Confirm new password',type='password',key='cp_cfm',disabled=_busy_cp)
            st.form_submit_button('Update Password',disabled=_busy_cp,on_click=_queue,args=('_busy_cp',))
        if _busy_cp:
            with st.spinner('Updating password...'):
                try:
                    _ok,_msg=auth.change_password(_auth_user['username'],st.session_state.get('cp_cur',''),st.session_state.get('cp_new',''),st.session_state.get('cp_cfm',''))
                    if _ok:
                        P.audit('password_changed',_auth_user['username'],_auth_role)
                        st.session_state['aiq_cp_flash']=('success',_msg)
                        st.session_state['_cp_clear']=True
                    else:
                        st.session_state['aiq_cp_flash']=('error',_msg)
                except Exception as _e:
                    st.session_state['aiq_cp_flash']=('error',f'Could not update password: {_e}')
                finally:
                    st.session_state['_busy_cp']=False
                    st.session_state['_cp_expand']=True
            st.rerun()
    with st.container(key='aiq_home_side'):
        st.button('Sign Out',icon=':material/logout:',key='sign_out_side',on_click=_sign_out)
        st.button('Back to Home',icon=':material/home:',key='back_home_side',on_click=_go_home)
if st.session_state.get('aiq_active_tab') not in ROLES[role]:
    st.session_state['aiq_active_tab']=ROLES[role][0]
with st.container(key='aiq_nav'):
    _picked=st.pills('Navigation',ROLES[role],selection_mode='single',default=st.session_state['aiq_active_tab'],format_func=lambda t:f"{ICONS[t]} {t}",label_visibility='collapsed',key=f'aiq_pills_{role}')
if _picked is not None and _picked in ROLES[role]:
    st.session_state['aiq_active_tab']=_picked
T={st.session_state['aiq_active_tab']:contextlib.nullcontext()}
def pick(key): return st.selectbox('Asset',sc.asset_id,key=key,format_func=lambda a:f"{a} - {A.set_index('asset_id').name[a]}")
if 'Dashboard' in T:
    with T['Dashboard']:
        f30=fail[(fail.failure_date>=P.END-pd.Timedelta(days=30))&fail.asset_id.isin(ids)]
        wo=ld('data/work_orders.csv',['opened_date'])
        c1=st.columns(4)
        c1[0].metric('Total assets',len(sc))
        c1[1].metric('Critical (risk)',int((sc.segment=='Critical').sum()))
        c1[2].metric('Availability',f'{sc.availability.mean():.1%}')
        c1[3].metric('Open work orders',int(wo[wo.asset_id.isin(ids)&(wo.status=='Open')].shape[0]))
        c2=st.columns(3)
        c2[0].metric('MTBF (h)',f'{sc.mtbf.mean():.0f}')
        c2[1].metric('MTTR (h)',f'{sc.mttr.mean():.1f}')
        c2[2].metric('Unplanned downtime 30d (h)',f'{f30.downtime_hours.sum():.0f}')
        a,b=st.columns(2); w=fail[fail.asset_id.isin(ids)].set_index('failure_date').downtime_hours.resample('W').sum().reset_index()
        a.plotly_chart(px.line(w,x='failure_date',y='downtime_hours',title='Weekly unplanned downtime (h)'))
        b.plotly_chart(px.scatter(sc,x='failure_prob',y='impact_score',color='segment',hover_name='name',title='Criticality matrix (impact x likelihood)'))
        a,b=st.columns(2); sg=sc.segment.astype(str).value_counts().reset_index(); sg.columns=['segment','n']
        a.plotly_chart(px.pie(sg,names='segment',values='n',hole=.62,title='Assets by risk segment'))
        with b:
            with st.container(key='aiq_health'):
                st.markdown('### Fleet health')
                st.caption(f"Availability · {sc.availability.mean():.1%}"); st.progress(float(min(sc.availability.mean(),1)))
                st.caption(f"Preventive maintenance ratio · {sc.preventive_ratio.mean():.1%}"); st.progress(float(min(sc.preventive_ratio.mean(),1)))
                st.caption(f"Assets below 50% failure risk · {(sc.failure_prob<.5).mean():.1%}"); st.progress(float((sc.failure_prob<.5).mean()))
if 'Assets' in T:
    with T['Assets']:
        q=st.text_input('Search'); f=sc[sc.name.str.contains(q,case=False)|sc.asset_id.str.contains(q,case=False)] if q else sc
        a,b,c=st.columns(3); ty=a.multiselect('Type',sorted(A.type.unique())); cl=b.multiselect('Criticality',['Low','Medium','High','Critical']); lo=c.multiselect('Location',sorted(A.location.unique()))
        if ty: f=f[f.type.isin(ty)]
        if cl: f=f[f.criticality.isin(cl)]
        if lo: f=f[f.location.isin(lo)]
        cols=['asset_id','name','type','location','criticality','status','failure_prob','rul_days','availability','bad_actor']
        if role!='CFO': st.dataframe(f[cols].round(3),height=420)
        else: st.dataframe(f[['asset_id','name','type','cost','current_book_value','status']],height=420)
        st.caption('Hierarchy roll-ups'); st.dataframe(Hm[Hm.asset_id.isin(f.asset_id)].head(200),height=250)
if 'Asset Detail' in T:
    with T['Asset Detail']:
        a=pick('ad'); r=Mx.set_index('asset_id').loc[a]; c=st.columns(4); c[0].metric('Failure prob (30d)',f'{r.failure_prob:.0%}'); c[1].metric('RUL (days)',f'{r.rul_days:.0f}'); c[2].metric('Criticality',r.criticality); c[3].metric('Availability',f'{r.availability:.1%}')
        st.write(r[['name','type','location','status','manufacturer','install_date','cost','current_book_value','expected_life_years','operator','engineer','source']].to_frame('value').astype(str))
        G=P.graph(); crit=dict(zip(A.asset_id,A.criticality)); st.write('**Children:**',P.get_children(G,a) or '-','| **Ancestors:**',P.get_ancestors(G,a) or '-','| **Critical path:**',' > '.join(P.get_critical_path(G,a,crit)))
        g=sens[sens.asset_id==a]
        if len(g): st.plotly_chart(px.line(g,x='timestamp',y=P.SENS,title='Sensor history'))
        else: st.info('No sensor data for this asset (new/unsensed) - prediction uses heuristic.')
        rp=ld('output/rul_predictions.csv',['timestamp']); rp=rp[rp.asset_id==a]
        if len(rp): st.plotly_chart(px.line(rp,x='timestamp',y='health_index',title='Degradation curve (health index)'))
        sh=ld('output/shap_latest.csv'); sh=sh[sh.asset_id==a]
        if len(sh): st.write('**Top-5 SHAP drivers:**',', '.join(sh.iloc[0,1:].astype(str)))
        m=mh[mh.asset_id==a].sort_values('opened_date',ascending=False); st.write('**Maintenance history**'); st.dataframe(m.head(30))
        _busy_wod=st.session_state.get('_busy_wod',False)
        st.button('Generate GenAI work order draft',key='wod',disabled=_busy_wod,on_click=_queue,args=('_busy_wod',))
        if _busy_wod:
            with st.spinner('Generating work order...'):
                try:
                    _prev=_genai_log_len()
                    _txt=P.work_order(a,r['name'],r.type,r.failure_prob,r.rul_days,P.sensor_symptoms(sens,a))
                    _src=_read_llm_source('work_order',_prev)
                    P.audit('genai_work_order',a,f'detail page | {_src}')
                    st.session_state['aiq_res_wod']=dict(asset_id=a,text=_txt,source=_src)
                except Exception as _e:
                    st.session_state['aiq_res_wod']=dict(asset_id=a,error=f'Failed to generate work order: {_e}')
                finally:
                    st.session_state['_busy_wod']=False
            st.rerun()
        _render_gen_result('aiq_res_wod','Work order',filter_asset=a)
if 'Maintenance' in T:
    with T['Maintenance']:
        s=ld('output/pm_schedule.csv',['start','end']); s=s[s.asset_id.isin(ids)]; st.dataframe(s.head(300),height=250)
        st.plotly_chart(px.timeline(s.head(60),x_start='start',x_end='end',y='asset_id',color='priority',title='PM schedule (Gantt, top 60)'))
        x=mh[mh.asset_id.isin(ids)].type.value_counts().reset_index(); st.plotly_chart(px.pie(x,names='type',values='count',title='Preventive vs corrective vs emergency'))
        st.dataframe(ld('output/reliability_metrics.csv').query('bad_actor').sort_values('failures',ascending=False).head(25),height=250)
if 'Sensor Monitoring' in T:
    with T['Sensor Monitoring']:
        sa=[a for a in sc.asset_id if a in set(sens.asset_id)]
        if not sa: st.warning('No sensor assets in scope.')
        else:
            a=st.selectbox('Sensor asset',sa,key='sm'); g=sens[sens.asset_id==a]; an=ld('output/sensor_anomalies.csv',['timestamp']); an=an[(an.asset_id==a)&an.flag]
            s=st.selectbox('Sensor',P.SENS); fg=px.line(g,x='timestamp',y=s); fg.add_scatter(x=an.timestamp,y=g.set_index('timestamp').loc[an.timestamp,s],mode='markers',marker=dict(color='red',size=9),name='anomaly')
            for t in an.timestamp: fg.add_vrect(x0=t-pd.Timedelta(hours=12),x1=t+pd.Timedelta(hours=12),fillcolor='red',opacity=.12,line_width=0)
            st.plotly_chart(fg); st.subheader('Live simulator')
            _busy_sim=st.session_state.get('_busy_sim',False)
            c=st.columns(3); steps=c[0].slider('Steps',10,60,30); dr=c[1].slider('Degradation intensity',0.,1.5,1.,.1); c[2].button('Start stream',key='btn_stream',disabled=_busy_sim,on_click=_queue,args=('_busy_sim',))
            if _busy_sim:
                try:
                    with st.spinner('Running live sensor simulation...'):
                        clf=_load_xgb_bundle('models/failure_classifier.pkl'); reg=_load_xgb_bundle('models/rul_predictor.pkl'); FE=clf['features']; lf=ld('output/latest_features.csv'); mu,sd=joblib.load('models/sensor_anomaly.pkl')[a]
                        h=g.tail(45).copy(); last=h.iloc[-1]; base=lf[lf.asset_id==a].iloc[0]; ph=st.empty(); mc=st.empty(); hist=[]; triggered=False; _latest=None
                        for i in range(steps):
                            d=dr*((i+1)/steps)**1.5; n=last.copy(); n['timestamp']=last.timestamp+pd.Timedelta(days=i+1)
                            n['temperature_c']=last.temperature_c+18*d+np.random.normal(0,1); n['vibration_mm_s']=last.vibration_mm_s+4*d+np.random.normal(0,.2); n['current_a']=last.current_a+6*d+np.random.normal(0,.5); n['oil_quality_index']=last.oil_quality_index-25*d; n['pressure_bar']=last.pressure_bar-1.2*d
                            h=pd.concat([h,n.to_frame().T],ignore_index=True)
                            for c_ in P.SENS+['rpm']: h[c_]=h[c_].astype(float)
                            h['timestamp']=pd.to_datetime(h.timestamp); f=P.feats(h).iloc[-1]; x=base.copy()
                            for k in f.index:
                                if k in x.index and k not in('asset_id','timestamp'): x[k]=f[k]
                            X=pd.DataFrame([x[FE].astype(float)]); p=float(clf['model'].predict_proba(X)[0,1]); rul=float(np.clip(reg['model'].predict(X)[0],0,365)); z=float(np.abs((h[list(P.RANGE.keys())].iloc[-1].values.astype(float)-mu)/sd).max()); a_=bool(z>=3)
                            _latest=dict(step=i+1,prob=p,rul=rul,z=z,alert=a_)
                            hist.append(dict(step=i+1,prob=p,rul=rul,z=z)); hd=pd.DataFrame(hist)
                            ph.plotly_chart(px.line(hd,x='step',y=['prob','rul','z'],title='Live: failure prob / RUL (d) / max |z|'),key=f'l{i}')
                            mc.write(f"Step {i+1}: failure prob **{p:.1%}**, RUL **{rul:.0f}d**, max |z| **{z:.2f}**, anomaly alert: **{'YES' if a_ else 'no'}**"); time.sleep(.1)
                            if p>.6:
                                triggered=True
                        if triggered and _latest is not None:
                            _lp,_lr,_lz,_la,_ls=_latest['prob'],_latest['rul'],_latest['z'],_latest['alert'],_latest['step']
                            st.warning(f"Simulated failure probability reached {_lp:.1%} at step {_ls} — generating draft work order from latest simulated readings.")
                            with st.spinner('Generating draft work order from latest simulated readings...'):
                                _prev=_genai_log_len()
                                _sym=P.sensor_symptoms(h,a)
                                _txt=P.work_order(a,A.set_index('asset_id').name[a],A.set_index('asset_id').type[a],_lp,_lr,_sym,anomaly_z=_lz,anomaly_alert=_la,sim_step=_ls,simulated=True)
                                _src=_read_llm_source('work_order',_prev)
                                P.audit('live_sim_work_order',a,f"step={_ls} | prob={_lp:.3f} | rul={_lr:.0f}d | z={_lz:.2f} | alert={'YES' if _la else 'no'} | {_src}")
                                st.session_state['aiq_res_sim_wo']=dict(asset_id=a,text=_txt,source=_src,metrics=_latest)
                        elif _latest is not None:
                            st.session_state.pop('aiq_res_sim_wo',None)
                    st.success('Live simulation completed.')
                except Exception as _e:
                    st.error(f'Simulation failed: {_e}')
                finally:
                    st.session_state['_busy_sim']=False
            _sim_res=st.session_state.get('aiq_res_sim_wo')
            if _sim_res and _sim_res.get('asset_id')==a and _sim_res.get('metrics'):
                _sm=_sim_res['metrics']
                st.caption(f"Draft basis (SIMULATED · Step {_sm['step']}): Failure prob **{_sm['prob']:.1%}** | RUL **{_sm['rul']:.0f}d** | max |z| **{_sm['z']:.2f}** | Anomaly alert **{'YES' if _sm['alert'] else 'NO'}** — for human review")
            _render_gen_result('aiq_res_sim_wo','Draft work order (simulated data)',filter_asset=a)
if 'Failure Prediction' in T:
    with T['Failure Prediction']:
        t=sc.sort_values('failure_prob',ascending=False).head(25); st.plotly_chart(px.bar(t,x='name',y='failure_prob',color='criticality',title='Top at-risk assets (30-day failure probability)'))
        st.dataframe(t[['asset_id','name','type','criticality','failure_prob','rul_days']].round(3)); sh=ld('output/shap_latest.csv'); st.dataframe(sh[sh.asset_id.isin(t.asset_id)])
        sg=ld('output/shap_global.csv').iloc[:,:2]; sg.columns=['feature','mean_abs_shap']; st.plotly_chart(px.bar(sg.head(12),x='mean_abs_shap',y='feature',orientation='h',title='Global SHAP importance'))
if 'RUL' in T:
    with T['RUL']:
        rp=ld('output/rul_predictions.csv',['timestamp']); sel=st.multiselect('Assets',[a for a in sc.sort_values('failure_prob',ascending=False).asset_id if a in set(rp.asset_id)][:40],default=list(sc.sort_values('failure_prob',ascending=False).asset_id.head(3)))
        st.plotly_chart(px.line(rp[rp.asset_id.isin(sel)],x='timestamp',y='health_index',color='asset_id',title='Degradation curves (health index 0-100)'))
        d=sc[['asset_id','name','rul_days']].copy(); d['predicted_failure_date']=P.END+pd.to_timedelta(d.rul_days,unit='D'); st.dataframe(d.sort_values('rul_days').head(50))
if 'Work Orders' in T:
    with T['Work Orders']:
        wo=ld('data/work_orders.csv',['opened_date']); wo=wo[wo.asset_id.isin(ids)]; cs=st.columns(3)
        for c,(s_,lbl) in zip(cs,[('Open','Open'),('In Progress','In Progress'),('Closed','Closed')]): c.subheader(f'{lbl} ({(wo.status==s_).sum()})'); c.dataframe(wo[wo.status==s_].sort_values('opened_date',ascending=False).head(15)[['wo_id','asset_id','priority','technician']],height=300)
        _busy_nwo=st.session_state.get('_busy_nwo',False)
        with st.form('newwo'):
            a=st.selectbox('Asset',sc.asset_id,key='nwo_asset',disabled=_busy_nwo); pri=st.selectbox('Priority',['Low','Medium','High','Urgent'],key='nwo_pri',disabled=_busy_nwo)
            st.form_submit_button('Create work order',disabled=_busy_nwo,on_click=_queue,args=('_busy_nwo',))
        if _busy_nwo:
            with st.spinner('Creating work order...'):
                try:
                    _a=st.session_state.get('nwo_asset',sc.asset_id.iloc[0]); _pri=st.session_state.get('nwo_pri','Medium')
                    full=ld('data/work_orders.csv'); nid=f'WO8{len(full):04d}'; full.loc[len(full)]=[nid,_a,'Corrective',str(P.END.date()),'T01','Open',_pri]; full.to_csv('data/work_orders.csv',index=False); P.audit('create_work_order',_a,nid); st.cache_data.clear()
                    st.session_state['aiq_nwo_flash']=('success',f'Created work order {nid}.')
                except Exception as _e:
                    st.session_state['aiq_nwo_flash']=('error',f'Failed to create work order: {_e}')
                finally:
                    st.session_state['_busy_nwo']=False
            st.rerun()
        _nwo_f=st.session_state.pop('aiq_nwo_flash',None)
        if _nwo_f:
            if _nwo_f[0]=='success': st.success(str(_nwo_f[1]))
            else: st.error(str(_nwo_f[1]))
        a=st.selectbox('GenAI draft for',sc.sort_values('failure_prob',ascending=False).asset_id,key='wog')
        _busy_wog=st.session_state.get('_busy_wog',False)
        st.button('Draft with GenAI',key='btn_wog',disabled=_busy_wog,on_click=_queue,args=('_busy_wog',))
        if _busy_wog:
            with st.spinner('Generating work order...'):
                try:
                    r=Mx.set_index('asset_id').loc[a]; _prev=_genai_log_len()
                    _txt=P.work_order(a,r['name'],r.type,r.failure_prob,r.rul_days,P.sensor_symptoms(sens,a))
                    _src=_read_llm_source('work_order',_prev)
                    st.session_state['aiq_res_wog']=dict(asset_id=a,text=_txt,source=_src)
                except Exception as _e:
                    st.session_state['aiq_res_wog']=dict(asset_id=a,error=f'Failed to generate work order: {_e}')
                finally:
                    st.session_state['_busy_wog']=False
            st.rerun()
        _render_gen_result('aiq_res_wog','Work order',filter_asset=a)
if 'Spare Parts' in T:
    with T['Spare Parts']:
        s=ld('output/spare_parts_policy.csv'); st.dataframe(s,height=300); a,b=st.columns(2); a.error(f'Stockouts: {int(s.stockout_flag.sum())} | Reorder needed: {int(s.reorder_flag.sum())}'); b.warning(f'Overstock: {int(s.overstock_flag.sum())}')
        st.plotly_chart(px.bar(s.head(20),x='part_id',y='risk_rank_score',color='stockout_flag',title='Top parts by stockout risk x criticality'))
if 'TCO' in T:
    with T['TCO']:
        t=tco.copy(); st.dataframe(t.sort_values('tco_per_year',ascending=False).head(100),height=300); st.plotly_chart(px.box(t,x='type',y='tco_per_year',title='TCO per year by asset type'))
        st.subheader('Replace vs Repair'); rp=t[t.recommendation=='Replace'].sort_values('tco_per_year',ascending=False); st.dataframe(rp[['asset_id','name','cost','repair_cost_3y','rul_days','tco_per_year']].head(30))
        if len(rp):
            a=st.selectbox('Capital recommendation for',rp.asset_id,key='cap_asset')
            _busy_cap=st.session_state.get('_busy_cap',False)
            st.button('Generate capital recommendation',key='btn_cap',disabled=_busy_cap,on_click=_queue,args=('_busy_cap',))
            if _busy_cap:
                with st.spinner('Generating recommendations...'):
                    try:
                        _prev=_genai_log_len()
                        _txt=P.capital(rp.set_index('asset_id',drop=False).loc[a])
                        _src=_read_llm_source('capital',_prev)
                        st.session_state['aiq_res_cap']=dict(asset_id=a,text=_txt,source=_src)
                    except Exception as _e:
                        st.session_state['aiq_res_cap']=dict(asset_id=a,error=f'Failed to generate recommendations: {_e}')
                    finally:
                        st.session_state['_busy_cap']=False
                st.rerun()
            _render_gen_result('aiq_res_cap','Capital recommendation',filter_asset=a)
if 'Reports' in T:
    with T['Reports']:
        k=st.selectbox('Report type',['work_orders','root_causes','capital_recommendations']); fs=sorted(os.listdir(f'output/{k}'))
        if fs: f=st.selectbox('File',fs); txt=open(f'output/{k}/{f}').read(); st.markdown(txt); st.download_button('Download',txt,f)
        _busy_rep=st.session_state.get('_busy_rep',False)
        st.button('Generate monthly asset health briefing',key='btn_rep',disabled=_busy_rep,on_click=_queue,args=('_busy_rep',))
        if _busy_rep:
            with st.spinner('Generating report...'):
                try:
                    sm=f"Assets {len(sc)}; high-risk {(sc.failure_prob>.5).sum()}; avg availability {sc.availability.mean():.1%}; bad actors {int(sc.bad_actor.sum())}; downtime last 30d {fail[(fail.failure_date>=P.END-pd.Timedelta(days=30))].downtime_hours.sum():.0f}h"
                    _prev=_genai_log_len()
                    _txt=P.llm('monthly_briefing','',f'Draft a concise monthly asset health briefing. Data: {sm}',f'MONTHLY ASSET HEALTH BRIEFING\n\n{sm}.\nPriorities: act on high-risk assets, review bad actors, close stockout gaps, and fund replacement candidates.')
                    _src=_read_llm_source('monthly_briefing',_prev)
                    st.session_state['aiq_res_rep']=dict(text=_txt,source=_src)
                except Exception as _e:
                    st.session_state['aiq_res_rep']=dict(error=f'Failed to generate report: {_e}')
                finally:
                    st.session_state['_busy_rep']=False
            st.rerun()
        _render_gen_result('aiq_res_rep','Monthly briefing')
if 'Admin' in T and _auth_role=='Admin':
    with T['Admin']:
        a,b=st.columns(2); a.subheader('Model metrics'); a.json({k:v for k,v in met.items() if k!='best_params'}); b.subheader('Asset taxonomy'); b.dataframe(A.groupby(['type','criticality']).size().unstack(fill_value=0))
        st.subheader('Criticality weights'); w=[st.slider(n,0.,1.,v,.05) for n,v in zip(['Safety','Production','Cost'],[.5,.3,.2])]
        _busy_crit=st.session_state.get('_busy_crit',False)
        st.button('Recompute criticality',key='btn_crit',disabled=_busy_crit,on_click=_queue,args=('_busy_crit',))
        if _busy_crit:
            with st.spinner('Recomputing criticality scores...'):
                try:
                    c2,sh=P.criticality(A,pr,Hm,rel,mh,tuple(w)); c2.to_csv('output/criticality.csv',index=False); P.audit('criticality_recompute','',str(w)); st.cache_data.clear()
                    st.session_state['aiq_crit_flash']=('success',f'Criticality recomputed. Top-20% share of downtime cost: {sh:.0f}%')
                except Exception as _e:
                    st.session_state['aiq_crit_flash']=('error',f'Failed to recompute criticality: {_e}')
                finally:
                    st.session_state['_busy_crit']=False
            st.rerun()
        _cf=st.session_state.pop('aiq_crit_flash',None)
        if _cf:
            if _cf[0]=='success': st.success(str(_cf[1]))
            else: st.error(str(_cf[1]))
        st.subheader('RBAC'); st.dataframe(pd.DataFrame({r:[t in v for t in ALL] for r,v in ROLES.items()},index=ALL))
        _busy_train=st.session_state.get('_busy_train',False)
        st.button('Retrain all models (~1 min)',key='btn_retrain',disabled=_busy_train,on_click=_queue,args=('_busy_train',))
        if _busy_train:
            with st.spinner('Retraining models...'):
                try:
                    P.run(lambda *a:None); st.cache_data.clear()
                    st.session_state['aiq_train_flash']=('success','All models retrained successfully.')
                except Exception as _e:
                    st.session_state['aiq_train_flash']=('error',f'Model retraining failed: {_e}')
                finally:
                    st.session_state['_busy_train']=False
            st.rerun()
        _tf=st.session_state.pop('aiq_train_flash',None)
        if _tf:
            if _tf[0]=='success': st.success(str(_tf[1]))
            else: st.error(str(_tf[1]))
        st.subheader('What-If simulator'); c=st.columns(3); mf=c[0].slider('Maintenance frequency x',.5,2.,1.,.1); fr=c[1].slider('Failure rate change %',-50,50,0); cc=c[2].slider('Maintenance cost change %',-30,50,0)
        n=len(Mx); fl=len(fail); mttr=fail.downtime_hours.mean(); nf=fl*(1+fr/100)/(mf**.5); dh=nf*mttr; base_dt=fl*mttr; lossr=Mx.criticality.map(P.LOSS).mean(); mc_=mh.cost.sum()/3
        newc=mc_*mf*(1+cc/100); up0=1-base_dt/(n*4320); up1=1-dh/(n*4320); k=st.columns(3); k[0].metric('Uptime',f'{up1:.3%}',f'{(up1-up0)*100:+.3f} pts'); k[1].metric('Downtime (h/180d)',f'{dh:.0f}',f'{dh-base_dt:+.0f}'); k[2].metric('Annual TCO impact ($)',f'{(newc-mc_)+(dh-base_dt)*2*lossr:+,.0f}')
        st.subheader('Logs'); l=st.selectbox('Log',['audit_log.csv','genai_log.csv']); 
        if os.path.exists(f'logs/{l}'): st.dataframe(pd.read_csv(f'logs/{l}').tail(100))
