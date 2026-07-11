import asyncio, json, time
from pathlib import Path
import aiohttp, websockets

SPOT_WS='wss://data-stream.binance.vision/stream?streams=nvdabusdt@bookTicker/nvdabusdt@aggTrade'
PERP_WS='wss://fstream.binance.com/stream?streams=nvdausdt@bookTicker/nvdausdt@aggTrade/nvdausdt@markPrice@1s'
SPOT_BBO='https://data-api.binance.vision/api/v3/ticker/bookTicker?symbol=NVDABUSDT'
PERP_BBO='https://fapi.binance.com/fapi/v1/ticker/bookTicker?symbol=NVDAUSDT'
PREMIUM='https://fapi.binance.com/fapi/v1/premiumIndexKlines?symbol=NVDAUSDT&interval=1m&limit=2'
OUT=Path('capture/events.jsonl'); OUT.parent.mkdir(parents=True,exist_ok=True)
fh=OUT.open('w',encoding='utf-8',buffering=1)
count=0

def emit(row):
 global count
 fh.write(json.dumps(row,separators=(',',':'))+'\n'); count+=1

def f(x): return None if x in (None,'') else float(x)

def norm(stream,d,recv_ns,venue):
 if stream.endswith('@bookTicker'):
  return {'venue':venue,'source':'websocket','event_type':'book_ticker','symbol':d.get('s'),'event_ms':d.get('E'),'transaction_ms':d.get('T'),'update_id':d.get('u'),'recv_ns':recv_ns,'bid':f(d.get('b')),'bid_qty':f(d.get('B')),'ask':f(d.get('a')),'ask_qty':f(d.get('A'))}
 if stream.endswith('@aggTrade'):
  return {'venue':venue,'source':'websocket','event_type':'agg_trade','symbol':d.get('s'),'event_ms':d.get('E'),'trade_ms':d.get('T'),'agg_trade_id':d.get('a'),'recv_ns':recv_ns,'price':f(d.get('p')),'qty':f(d.get('q')),'buyer_is_maker':d.get('m')}
 if '@markPrice' in stream:
  return {'venue':'perp','source':'websocket','event_type':'mark_price','symbol':d.get('s'),'event_ms':d.get('E'),'recv_ns':recv_ns,'mark_price':f(d.get('p')),'index_price':f(d.get('i')),'estimated_settle_price':f(d.get('P')),'funding_rate':f(d.get('r')),'next_funding_ms':d.get('T')}

async def consume(name,url,stop):
 attempt=0
 while not stop.is_set():
  try:
   async with websockets.connect(url,ping_interval=20,ping_timeout=20,max_queue=20000) as ws:
    attempt=0
    async for raw in ws:
     p=json.loads(raw); row=norm(p.get('stream',''),p.get('data',p),time.time_ns(),name)
     if row: emit(row)
     if stop.is_set(): break
  except asyncio.CancelledError: raise
  except Exception as e:
   attempt+=1; emit({'venue':name,'source':'websocket','event_type':'collector_error','recv_ns':time.time_ns(),'error':repr(e),'attempt':attempt}); await asyncio.sleep(min(2**min(attempt,5),30))

async def poll_bbo(stop):
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
  while not stop.is_set():
   for venue,url in [('spot',SPOT_BBO),('perp',PERP_BBO)]:
    try:
     async with s.get(url) as r:
      d=await r.json(); recv=time.time_ns()
      if r.status!=200: raise RuntimeError(f'HTTP {r.status}: {d}')
      emit({'venue':venue,'source':'rest','event_type':'book_ticker','symbol':d.get('symbol'),'event_ms':d.get('time'),'recv_ns':recv,'bid':f(d.get('bidPrice')),'bid_qty':f(d.get('bidQty')),'ask':f(d.get('askPrice')),'ask_qty':f(d.get('askQty'))})
    except Exception as e: emit({'venue':venue,'source':'rest','event_type':'bbo_poll_error','recv_ns':time.time_ns(),'error':repr(e)})
   try: await asyncio.wait_for(stop.wait(),timeout=0.5)
   except asyncio.TimeoutError: pass

async def premium(stop):
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
  while not stop.is_set():
   try:
    async with s.get(PREMIUM) as r:
     body=await r.json(); recv=time.time_ns()
     if r.status!=200: raise RuntimeError(f'HTTP {r.status}: {body}')
     if body:
      k=body[-1]; emit({'venue':'perp','source':'rest','event_type':'premium_index_kline','symbol':'NVDAUSDT','recv_ns':recv,'open_ms':int(k[0]),'open':float(k[1]),'high':float(k[2]),'low':float(k[3]),'close':float(k[4]),'close_ms':int(k[6])})
   except Exception as e: emit({'venue':'perp','source':'rest','event_type':'premium_poll_error','recv_ns':time.time_ns(),'error':repr(e)})
   try: await asyncio.wait_for(stop.wait(),timeout=5)
   except asyncio.TimeoutError: pass

async def main():
 stop=asyncio.Event(); started=time.time_ns()
 tasks=[asyncio.create_task(consume('spot',SPOT_WS,stop)),asyncio.create_task(consume('perp',PERP_WS,stop)),asyncio.create_task(poll_bbo(stop)),asyncio.create_task(premium(stop))]
 try: await asyncio.sleep(90)
 finally:
  stop.set()
  for t in tasks: t.cancel()
  await asyncio.gather(*tasks,return_exceptions=True)
  ended=time.time_ns(); fh.close()
  Path('capture/run_summary.json').write_text(json.dumps({'started_ns':started,'ended_ns':ended,'duration_seconds':(ended-started)/1e9,'rows':count},indent=2))

asyncio.run(main())
