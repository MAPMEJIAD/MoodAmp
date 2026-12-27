#version 330 core
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in vec4 ids;
layout(location=4) in vec4 weights;
uniform mat4 joint[30];
uniform mat4 camera;
uniform vec2 hemBlend;
uniform vec2 chestOffset;
uniform vec4 expression;
uniform int kind;
out vec3 P, N;
out vec2 uv;
void main(){
    mat4 skin=joint[int(ids.x)];
    if(weights.x<.99999)
        skin=skin*weights.x+joint[int(ids.y)]*weights.y+
             joint[int(ids.z)]*weights.z+joint[int(ids.w)]*weights.w;
    vec3 pos=point;
    if(kind==11 || kind==12){
        pos.x+=expression.x;
        pos.z+=expression.y;
    }
    if(kind>=11 && kind<=16 && kind!=13){
        if(kind==15) pos.z+=expression.w*(abs(pos.x)-.04)*.09;
        else if(kind!=14){
            float middle=1.475+.016*pos.x;
            pos.z=mix(pos.z,middle,expression.z*(kind==16?.78:.99));
            pos.y+=expression.z*(kind==16?-.006:.017);
        }
    }
    // Keep the garment, tie and torso together. Exclude the arm and hand
    // islands sharing the same material by checking the dominant bone.
    if((kind==2 || kind==4 || kind==5 || kind==7 || kind==8) && ids.x<=2.){
        float soft=smoothstep(1.165,1.23,pos.z)*(1.-smoothstep(1.285,1.34,pos.z));
        soft*=1.-smoothstep(-.012,.063,pos.y);
        pos.yz+=soft*chestOffset;
    }
    vec4 world=skin*vec4(pos,1.);
    N=mat3(skin)*normal;
    if(kind==6){
        // Follow the raised thigh instead of stretching the front panel
        // through it. Preserve the waist and blend into the standing drape.
        float fall=clamp((texcoord.y-.185)/.347,0.,1.14);
        float u=texcoord.x;
        float arc=(u-.59)*11.3;
        float reach=.54*fall*fall;
        vec3 axis=mix(vec3(.040,.06,.95),vec3(-.016,-.29,1.035),reach);
        vec3 raised=axis+vec3(.113*sin(arc),.029*cos(arc)-.011*sin(arc),.111*cos(arc));
        float wrap=smoothstep(.50,.625,u)*(1.-smoothstep(.795,.92,u));
        world=mix(world,joint[13]*vec4(raised,1.),wrap*smoothstep(.13,.29,texcoord.y));
        // Maintain clearance around the supporting thigh at the front hem.
        vec3 hip=(joint[10]*vec4(-.119,.072,.951,1.)).xyz;
        vec3 leg=mat3(joint[10])*vec3(-.049,.102,-.409);
        float t=clamp(dot(world.xyz-hip,leg)/dot(leg,leg),0.,1.);
        vec3 delta=world.xyz-hip-t*leg;
        float r=.101-.052*t*t;
        float push=max(0.,r-length(delta));
        world.xyz+=delta/max(.01,length(delta))*push*smoothstep(.20,.33,texcoord.y)
                   *(1.-smoothstep(.50,.57,u));
        // The GLB has the raised thigh baked into the skirt. On the floor
        // fit one continuous hem around both thighs, even in a deep squat.
        float angle=(texcoord.x-.5)*7.270;
        float along=clamp((.30*fall-.09)/.40,0.,.66);
        vec3 right=(joint[10]*vec4(mix(vec3(-.108,.088,.951),vec3(-.157,.19,.542),along),1.)).xyz;
        vec3 left=(joint[13]*vec4(mix(vec3(.021,.060,.951),vec3(-.022,-.290,1.04),along),1.)).xyz;
        float side=sin(angle);
        vec3 center=mix(right,left,.5+.5*side);
        center.z+=max(0.,.09-.30*fall);
        vec3 drape=center+vec3((.12+.016*fall)*side,-(.134+.013*fall)*cos(angle),0.);
        float w=smoothstep(.15,.34,texcoord.y)*hemBlend.x;
        world.xyz=mix(world.xyz,drape,w);
        N=mix(N,vec3(side,-cos(angle),.1),w*hemBlend.y);
    }
    if(kind==40){
        // Use chest coordinates for the tension line. Only push the band
        // out where the straight span would enter the clothing.
        mat3 chest=mat3(joint[2]);
        vec3 pin=transpose(chest)*(world.xyz-joint[2][3].xyz);
        vec3 p=mix(pin,normal,ids.y);
        if(normal.x>0.){
            float z=(p.z-1.228)/.141;
            float surface=.075-.172*sqrt(max(0.,1.-z*z));
            float contact=smoothstep(0.,.20,ids.y)*(1.-smoothstep(.88,1.,ids.y));
            p.y-=contact*max(0.,p.y-surface);
        }
        p.x+=texcoord.x*.021;
        world=joint[2]*vec4(p,1.);
        N=chest*vec3(0.,-1.,0.);
    }
    gl_Position=camera*world;
    P=point;
    uv=texcoord;
}
