import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

typedef Json = Map<String, dynamic>;
String nonce() {
  final r=math.Random.secure();
  return List.generate(16,(_)=>r.nextInt(256).toRadixString(16).padLeft(2,'0')).join();
}
void main()=>runApp(MaterialApp(debugShowCheckedModeBanner:false,
  theme:ThemeData.dark(useMaterial3:true),home:const Review()));
class Review extends StatefulWidget {
  const Review({super.key});
  @override
  State<Review> createState()=>_ReviewState();
}
class _ReviewState extends State<Review>{
  final endpoint=TextEditingController(),token=TextEditingController();
  final focus=FocusNode();
  final session=nonce();
  String? base,secret;
  Json? q,stats,manifest;
  Future<Json?>? pending;
  String request=nonce(),error='';
  bool busy=false,reveal=false,seen=false,dashboard=false;
  double zoom=1000;
  @override
  void dispose(){endpoint.dispose();token.dispose();focus.dispose();super.dispose();}
  Future<Json> api(String path,{Json? body}) async {
    final uri=Uri.parse(base!+path);
    final headers={'Authorization':'Bearer $secret','Content-Type':'application/json'};
    final r=await (body==null?http.get(uri,headers:headers):http.post(uri,headers:headers,body:jsonEncode(body))).timeout(const Duration(seconds:30));
    if(r.statusCode!=200)throw Exception('API '+r.statusCode.toString()+': '+r.body);
    return jsonDecode(r.body) as Json;
  }
  Future<Json?> next([String exclude='']) async =>
    (await api('/api/next?session=$session&exclude=$exclude'))['candidate'] as Json?;
  void install(Json? value){
    q=value;reveal=false;seen=false;request=nonce();
    pending=value==null?null:next(value['id'] as String);
    pending?.then<void>((_) {},onError:(Object _,StackTrace __){});
  }
  Future<void> run(Future<void> Function() job) async {
    if(busy)return;
    setState((){busy=true;error='';});
    try{await job();}catch(e){if(mounted)setState(()=>error=e.toString());}
    finally{if(mounted){setState(()=>busy=false);if(base!=null)focus.requestFocus();}}
  }
  Future<void> connect() async {
    final b=endpoint.text.trim().replaceAll(RegExp(r'/+$'),'');
    final u=Uri.tryParse(b);
    if(u==null||!u.hasAuthority||!(u.scheme=='https'||(u.scheme=='http'&&['localhost','127.0.0.1'].contains(u.host)))||token.text.trim().isEmpty){
      setState(()=>error='Enter an HTTPS URL and access token.');return;
    }
    await run(()async{
      base=b;secret=token.text.trim();
      try{final p=await api('/api/progress');final v=await next();if(mounted)setState((){stats=p;install(v);token.clear();});}
      catch(_){base=null;secret=null;rethrow;}
    });
  }
  Future<void> refresh() async {
    final p=await api('/api/progress');if(mounted)setState(()=>stats=p);
  }
  Future<void> advance() async {
    Json? v;
    try{v=await pending;}catch(_){v=await next();}
    v??=await next();
    if(mounted)setState(()=>install(v));
  }
  Future<void> decide(String value) async {
    if(q==null||busy||dashboard)return;
    await run(()async{
      await api('/api/answers',body:{'session':session,'candidate_id':q!['id'],'request_id':request,'answer':value,'evidence_shown':seen});
      if(mounted)setState(()=>q=null);
      await advance();await refresh();
    });
  }
  Future<void> skip() async {
    if(q==null||busy)return;
    await run(()async{await api('/api/skip',body:{'session':session,'candidate_id':q!['id']});if(mounted)setState(()=>q=null);await advance();});
  }
  Future<void> reload()=>run(()async{final v=await next();if(mounted)setState(()=>install(v));await refresh();});
  Future<void> undo()=>run(()async{await api('/api/answers/undo',body:{'session':session});final v=await next();if(mounted)setState(()=>install(v));await refresh();});
  void evidence()=>setState((){reveal=!reveal;seen=seen||reveal;});
  KeyEventResult key(FocusNode _,KeyEvent e){
    if(e is! KeyDownEvent||busy||dashboard||base==null)return KeyEventResult.ignored;
    final k=e.logicalKey;
    if(k==LogicalKeyboardKey.digit1){decide('tap');}
    else if(k==LogicalKeyboardKey.digit2){decide('not_tap');}
    else if(k==LogicalKeyboardKey.digit3){decide('unsure');}
    else if(k==LogicalKeyboardKey.space){skip();}
    else if(k==LogicalKeyboardKey.keyZ){undo();}
    else if(k==LogicalKeyboardKey.keyE){evidence();}
    else{return KeyEventResult.ignored;}
    return KeyEventResult.handled;
  }
  @override
  Widget build(BuildContext context){
    final p=stats??{};
    final item=q;
    return Scaffold(
      appBar:AppBar(title:const Text('TAP / LABELING'),actions:[
        if(base!=null)...[
          TextButton(onPressed:busy?null:()=>setState(()=>dashboard=!dashboard),child:Text(dashboard?'Review':'Overview')),
          IconButton(onPressed:busy?null:reload,icon:const Icon(Icons.refresh)),
          IconButton(onPressed:busy?null:()=>setState((){base=null;secret=null;q=null;stats=null;pending=null;dashboard=false;}),icon:const Icon(Icons.logout)),
        ]
      ]),
      body:base==null?Center(child:SingleChildScrollView(padding:const EdgeInsets.all(24),child:SizedBox(width:420,child:Column(mainAxisSize:MainAxisSize.min,crossAxisAlignment:CrossAxisAlignment.stretch,children:[
        const Text('Connect to ML server',style:TextStyle(fontSize:26)),
        const SizedBox(height:20),
        TextField(controller:endpoint,decoration:const InputDecoration(labelText:'HTTPS API URL')),
        TextField(controller:token,obscureText:true,decoration:const InputDecoration(labelText:'Access token'),onSubmitted:(_)=>connect()),
        const SizedBox(height:20),FilledButton(onPressed:busy?null:connect,child:const Text('Connect')),
        SelectableText(error),
      ])))):Focus(focusNode:focus,autofocus:true,onKeyEvent:key,child:Padding(padding:const EdgeInsets.all(16),child:Column(crossAxisAlignment:CrossAxisAlignment.stretch,children:[
        Wrap(spacing:24,runSpacing:8,children:[for(final k in ['total','answered','tap','not_tap','unsure']) Text('$k: '+(p[k]??0).toString(),style:const TextStyle(fontSize:17))]),
        const SizedBox(height:8),
        if(busy)const LinearProgressIndicator(),
        if(error.isNotEmpty)SelectableText(error,style:const TextStyle(color:Colors.orangeAccent)),
        const SizedBox(height:8),
        if(dashboard)Expanded(child:ListView(children:[
          Text('Contact unverified: '+(p['contact_unverified']??0).toString()+' candidates. Research only until validated.'),
          for(final r in (p['inventory'] as List? ?? [])) Text([r['kind'],'fold',r['fold'],r['quality'],r['files'],'files'].join(' | ')),
          const SizedBox(height:20),
          FilledButton(onPressed:busy?null:()=>run(()async{final v=await api('/api/export',body:{});if(mounted)setState(()=>manifest=v);}),child:const Text('Export event decisions')),
          if(manifest!=null)SelectableText(const JsonEncoder.withIndent('  ').convert(manifest)),
        ]))
        else if(item==null)Expanded(child:Center(child:TextButton(onPressed:busy?null:reload,child:Text(busy?'Loading...':'Reload queue'))))
        else ...[
          Wrap(spacing:12,runSpacing:8,crossAxisAlignment:WrapCrossAlignment.center,children:[
            Text('Event '+(item['id'] as String).substring(0,10)),
            Text('Contact: '+item['quality'].toString()),
            SegmentedButton<double>(segments:const [ButtonSegment(value:250.0,label:Text('250 ms')),ButtonSegment(value:500.0,label:Text('500 ms')),ButtonSegment(value:1000.0,label:Text('1 s'))],selected:{zoom},onSelectionChanged:(v)=>setState(()=>zoom=v.first)),
            TextButton(onPressed:evidence,child:Text(reveal?'Hide evidence [E]':'Reveal evidence [E]')),
          ]),
          if(reveal)Text([item['kind'],item['sources'],item['reason']].join(' | ')),
          Expanded(child:Card(child:Padding(padding:const EdgeInsets.all(8),child:CustomPaint(painter:Signals(item['trace'] as Json,zoom,reveal),child:const SizedBox.expand())))),
          Wrap(alignment:WrapAlignment.center,spacing:12,runSpacing:8,children:[
            for(final v in ['tap','not_tap','unsure']) FilledButton(onPressed:busy?null:()=>decide(v),child:Text((['tap','not_tap','unsure'].indexOf(v)+1).toString()+'  '+v.toUpperCase())),
            OutlinedButton(onPressed:busy?null:skip,child:const Text('Skip [Space]')),
            OutlinedButton(onPressed:busy?null:undo,child:const Text('Undo [Z]')),
          ]),
          const Text('Center marker = candidate, not onset. Pointer and beat hidden by default.',textAlign:TextAlign.center),
        ],
      ]))),
    );
  }
}
class Signals extends CustomPainter{
  Signals(this.data,this.zoom,this.reveal);
  final Json data;final double zoom;final bool reveal;
  void label(Canvas c,String s,Offset p){
    final t=TextPainter(text:TextSpan(text:s,style:const TextStyle(color:Colors.white70,fontSize:11)),textDirection:TextDirection.ltr)..layout();t.paint(c,p);
  }
  @override
  void paint(Canvas c,Size size){
    final t=(data['t'] as List).cast<num>();
    final signals=data['signals'] as Json;
    final names=<String>['ACC X','ACC Y','ACC Z','EMG 1','EMG 2','EMG 3'];
    final v=<List<num>>[for(final n in names)(signals[n] as List).cast<num>()];
    if(reveal){for(final n in ['pointer','metronome']){if(data[n]!=null){names.add(n);v.add((data[n] as List).cast<num>());}}}
    final w=math.max(1.0,size.width-80),h=math.max(1.0,size.height-26),lane=h/names.length;
    double x(num z)=>65+(z+zoom)/(2*zoom)*w;
    final grid=Paint()..color=Colors.white12..strokeWidth=1;
    for(var k=0;k<=8;k++){final xx=65+w*k/8;c.drawLine(Offset(xx,0),Offset(xx,h),grid);if(k%2==0)label(c,(-zoom+k*zoom/4).round().toString(),Offset(xx-15,h+3));}
    final a=v.take(3).expand((x)=>x).fold<double>(.5,(a,b)=>math.max(a,b.toDouble()));
    final e=v.skip(3).take(3).expand((x)=>x).fold<double>(.5,(a,b)=>math.max(a,b.toDouble()));
    for(var i=0;i<v.length;i++){
      final y=i*lane,baseline=y+lane*.86;
      final max=i<3?a:i<6?e:v[i].fold<double>(1,(a,b)=>math.max(a,b.abs().toDouble()));
      label(c,names[i],Offset(0,y+lane*.3));
      c.drawLine(Offset(65,baseline),Offset(65+w,baseline),grid);
      c.save();c.clipRect(Rect.fromLTWH(65,y,w,lane));
      final path=Path();
      for(var j=0;j<t.length;j++){final xx=x(t[j]),yy=baseline-v[i][j].toDouble()/max*lane*.75;if(j==0){path.moveTo(xx,yy);}else{path.lineTo(xx,yy);}}
      c.drawPath(path,Paint()..color=(i<3?Colors.tealAccent:i<6?Colors.amberAccent:Colors.white70)..strokeWidth=1.4..style=PaintingStyle.stroke);
      c.restore();
    }
    c.drawLine(Offset(x(0),0),Offset(x(0),h),Paint()..color=Colors.amber..strokeWidth=1.5);
  }
  @override
  bool shouldRepaint(covariant Signals old)=>old.data!=data||old.zoom!=zoom||old.reveal!=reveal;
}
